"""Crossref DOI link detection, metadata access, PDF downloads, and Discord rendering."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html
from io import BytesIO
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from doi_fetcher import fetch_pdf_by_doi
from scihub_cli import SciHubClient

import discord

from bot.modules.arxiv import ABSTRACT_LIMIT, PAPER_CACHE_TTL
from bot.tldr import generate_tldr
from bot.utils import (
    DeletableView,
    RetryView,
    guard_discord_upload,
    render_math,
)


DOI_URL_RE = re.compile(
    r"https?://(?:doi\.org|dx\.doi\.org)/(10\.\d{4,9}/[-._;()/:A-Z0-9]+)",
    re.IGNORECASE,
)
CROSSREF_API_URL = "https://api.crossref.org/works/{}"
PDF_TIMEOUT = 60
# Sci-Hub mirror domains are volatile, so we seed with well-known ones and
# refresh the list from Wikipedia. scihub-cli probes every candidate
# article-specifically, blacklists failing mirrors for 5 minutes, and caches
# the working mirror for an hour, which makes down mirrors switch over
# automatically. SCIHUB_MIRROR (comma-separated URLs) pins an explicit list.
SCIHUB_FALLBACK_MIRRORS = (
    "https://sci-hub.se",
    "https://sci-hub.ru",
    "https://sci-hub.st",
    "https://sci-hub.su",
    "https://sci-hub.red",
    "https://sci-hub.box",
    "https://sci-hub.ren",
    "https://sci-hub.wf",
)
SCIHUB_MIRROR_PAGE = "https://en.wikipedia.org/wiki/Sci-Hub"
SCIHUB_DOMAIN_RE = re.compile(r"https?://(sci-hub\.[a-z]{2,})", re.IGNORECASE)
MIRROR_DISCOVERY_TTL = 6 * 3600
SCIHUB_MIRRORS = [
    mirror.strip()
    for mirror in os.environ.get("SCIHUB_MIRROR", "").split(",")
    if mirror.strip()
] or None
_mirrors_lock = threading.Lock()
_mirrors_cache: tuple[float, list[str]] | None = None
# Libgen mirrors used as a fallback after scihub-cli, via doi-fetcher.
# Mirrors auto-rotate: the last working mirror is preferred for an hour,
# and mirrors that fail are blacklisted for five minutes before retrying.
LIBGEN_MIRRORS = ("li", "is", "rs", "st", "bz", "ad", "cv", "so", "vc")
LIBGEN_PREFERRED_TTL = 3600
LIBGEN_FAILURE_COOLDOWN = 300
_libgen_lock = threading.Lock()
_libgen_preferred: str | None = None
_libgen_preferred_time = 0.0
_libgen_failed: dict[str, float] = {}
LOGGER = logging.getLogger(__name__)


def _discover_mirrors() -> list[str]:
    """Return candidate Sci-Hub mirror URLs, refreshed from Wikipedia.

    Results are cached in memory for MIRROR_DISCOVERY_TTL; the fallback list
    is used when discovery fails.
    """
    global _mirrors_cache
    with _mirrors_lock:
        if _mirrors_cache and time.monotonic() - _mirrors_cache[0] < MIRROR_DISCOVERY_TTL:
            return list(_mirrors_cache[1])
        discovered = list(SCIHUB_FALLBACK_MIRRORS)
        try:
            request = Request(SCIHUB_MIRROR_PAGE, headers={"User-Agent": "Pipxiv/1.0"})
            with urlopen(request, timeout=15) as response:
                page = response.read().decode("utf-8", "replace")
            for match in SCIHUB_DOMAIN_RE.finditer(page):
                url = f"https://{match.group(1).lower()}"
                if url not in discovered:
                    discovered.append(url)
        except Exception:
            LOGGER.warning("Sci-Hub mirror discovery failed; using the fallback list")
        _mirrors_cache = (time.monotonic(), discovered)
        return list(discovered)


@dataclass(frozen=True)
class CrossrefWork:
    doi: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    published: str
    url: str


def extract_doi(content: str) -> str | None:
    """Return the first DOI from a doi.org link in a message."""
    match = DOI_URL_RE.search(content)
    return match.group(1).rstrip(".,;:)") if match else None


def _clean_abstract(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", html.unescape(value))
    return " ".join(text.split())


def _date(message: dict[str, object]) -> str:
    parts = message.get("date-parts")
    if not isinstance(parts, list) or not parts or not isinstance(parts[0], list):
        return ""
    return "-".join(str(part) for part in parts[0])


def parse_crossref_response(payload: bytes, requested_doi: str) -> CrossrefWork:
    """Parse one Crossref REST API work response."""
    result = json.loads(payload).get("message", {})
    doi = str(result.get("DOI") or requested_doi)
    titles = result.get("title", [])
    title = str(titles[0]) if isinstance(titles, list) and titles else doi
    authors = tuple(
        " ".join(str(author.get(part)) for part in ("given", "family") if author.get(part))
        for author in result.get("author", [])
        if isinstance(author, dict) and (author.get("given") or author.get("family"))
    )
    published = _date(result.get("published", {})) or _date(result.get("issued", {}))
    return CrossrefWork(
        doi=doi,
        title=title,
        abstract=_clean_abstract(result.get("abstract")),
        authors=authors,
        published=published,
        url=f"https://doi.org/{doi}",
    )


def fetch_work(doi: str) -> CrossrefWork:
    request = Request(
        CROSSREF_API_URL.format(quote(doi, safe="")),
        headers={"User-Agent": "Pipxiv/1.0 (mailto:crossref@pipxiv.local)"},
    )
    with urlopen(request, timeout=15) as response:
        return parse_crossref_response(response.read(), doi)


def _cache_directory() -> Path:
    return Path(os.environ.get("PIPXIV_CACHE_DIR", "data/cache")) / "doi"


def _cache_key(doi: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", doi)


def _clear_expired_cache(directory: Path) -> None:
    cutoff = datetime.now(timezone.utc) - PAPER_CACHE_TTL
    for pdf_path in directory.glob("*.pdf"):
        if datetime.fromtimestamp(pdf_path.stat().st_mtime, timezone.utc) < cutoff:
            pdf_path.unlink(missing_ok=True)


def _fetch_from_scihub(doi: str, staging: Path, pdf_path: Path) -> bool:
    """Try scihub-cli's multi-source routing; return True on a valid PDF."""
    client = SciHubClient(
        output_dir=str(staging),
        mirrors=SCIHUB_MIRRORS or _discover_mirrors(),
        timeout=PDF_TIMEOUT,
        retries=1,
    )
    try:
        result = client.download_paper(doi)
    except Exception:
        LOGGER.warning("scihub-cli failed for %s", doi, exc_info=True)
        return False
    if not result.success or not result.file_path:
        LOGGER.info("scihub-cli found no PDF for %s: %s", doi, result.error or "no result")
        return False
    Path(result.file_path).replace(pdf_path)
    payload = pdf_path.read_bytes()
    if not payload.startswith(b"%PDF"):
        pdf_path.unlink(missing_ok=True)
        return False
    return True


def _libgen_order() -> list[str]:
    """Return Libgen mirrors to try: the last working one first, skipping
    mirrors that failed within the cooldown window."""
    now = time.monotonic()
    with _libgen_lock:
        remaining = [
            mirror
            for mirror in LIBGEN_MIRRORS
            if now - _libgen_failed.get(mirror, 0.0) >= LIBGEN_FAILURE_COOLDOWN
        ] or list(LIBGEN_MIRRORS)
        if (
            _libgen_preferred
            and _libgen_preferred in remaining
            and now - _libgen_preferred_time < LIBGEN_PREFERRED_TTL
        ):
            remaining.remove(_libgen_preferred)
            remaining.insert(0, _libgen_preferred)
        return remaining


def _mark_libgen(mirror: str, succeeded: bool) -> None:
    global _libgen_preferred, _libgen_preferred_time
    now = time.monotonic()
    with _libgen_lock:
        if succeeded:
            _libgen_preferred = mirror
            _libgen_preferred_time = now
            _libgen_failed.pop(mirror, None)
        else:
            _libgen_failed[mirror] = now


def _fetch_from_libgen(doi: str, pdf_path: Path) -> bool:
    """Try Libgen mirrors with auto-rotation; return True on a valid PDF."""
    for mirror in _libgen_order():
        try:
            fetch_pdf_by_doi(
                doi,
                output_dir=str(pdf_path.parent),
                filename=pdf_path.name,
                mirror=mirror,
                fallback_mirrors=[],
                timeout=PDF_TIMEOUT,
            )
            payload = pdf_path.read_bytes()
        except (OSError, LookupError, ValueError, RuntimeError):
            _mark_libgen(mirror, False)
            continue
        if payload.startswith(b"%PDF"):
            _mark_libgen(mirror, True)
            return True
        pdf_path.unlink(missing_ok=True)
        _mark_libgen(mirror, False)
    return False


def fetch_pdf(doi: str) -> bytes:
    """Download the paper PDF, caching the result.

    Tries scihub-cli's multi-source routing first (OpenAlex, Europe PMC,
    OpenAIRE, Unpaywall, arXiv, and Sci-Hub mirrors), then falls back to
    Libgen via doi-fetcher. Raises ValueError when no source can provide
    a PDF.
    """
    directory = _cache_directory()
    directory.mkdir(parents=True, exist_ok=True)
    _clear_expired_cache(directory)
    pdf_path = directory / f"{_cache_key(doi)}.pdf"
    if pdf_path.exists():
        cached = pdf_path.read_bytes()
        if cached.startswith(b"%PDF"):
            return cached
        pdf_path.unlink(missing_ok=True)
    staging = directory / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    if _fetch_from_scihub(doi, staging, pdf_path):
        return pdf_path.read_bytes()
    if _fetch_from_libgen(doi, pdf_path):
        return pdf_path.read_bytes()
    raise ValueError(f"No source could provide a PDF for {doi}")


def work_message_content(content: str, work: CrossrefWork) -> str:
    """Replace the submitted DOI URL while preserving the user's context."""
    match = DOI_URL_RE.search(content)
    work_link = discord.utils.escape_markdown(work.title)
    if not match:
        return work_link
    return content[: match.start()] + work_link + content[match.end() :]


def work_embed(work: CrossrefWork, author: discord.abc.User, tldr: str | None = None) -> discord.Embed:
    embed = discord.Embed(
        title=work.title[:256],
        url=work.url,
        description=render_math(
            work.abstract[: ABSTRACT_LIMIT - 3] + ("..." if len(work.abstract) > ABSTRACT_LIMIT else "")
        ),
        color=discord.Color.green(),
    )
    embed.set_author(name=f"DOI:{work.doi}")
    if work.authors:
        embed.add_field(name="Authors", value=", ".join(work.authors)[:1024], inline=False)
    if work.published:
        embed.add_field(name="Published", value=work.published)
    if tldr:
        embed.add_field(name="TLDR", value=render_math(tldr), inline=False)
    embed.set_footer(text=f"Posted by {author.display_name}")
    return embed


class CrossrefModule:
    """Handle DOI links through Crossref metadata."""

    def matches(self, content: str) -> bool:
        return extract_doi(content) is not None

    async def handle(self, message: discord.Message) -> None:
        doi = extract_doi(message.content)
        if not doi:
            return

        try:
            work = await asyncio.to_thread(fetch_work, doi)
            pdf = None
            try:
                pdf = await asyncio.to_thread(fetch_pdf, doi)
            except Exception:
                LOGGER.exception("Failed to fetch PDF for DOI %s", doi)
            pdf_for_tldr = pdf
            pdf = guard_discord_upload(pdf, module="DOI", item=doi)
            try:
                tldr = await asyncio.to_thread(
                    generate_tldr, work.abstract, pdf=pdf_for_tldr, title=work.title
                )
            except Exception:
                LOGGER.exception("Failed to generate TLDR for DOI %s", doi)
                tldr = None
            await message.channel.send(
                content=work_message_content(message.content, work),
                allowed_mentions=discord.AllowedMentions.none(),
            )
            await message.channel.send(
                embed=work_embed(work, message.author, tldr),
                view=DeletableView(work.url, message.author.id),
                file=discord.File(BytesIO(pdf), filename=f"doi-{_cache_key(doi)}.pdf") if pdf else None,
                allowed_mentions=discord.AllowedMentions.none(),
            )
            await message.delete()
        except (json.JSONDecodeError, ValueError):
            await message.reply(
                "I couldn't find that DOI paper.",
                mention_author=False,
                view=RetryView(lambda: self.handle(message)),
            )
        except Exception:
            LOGGER.exception("Failed to process DOI %s", doi)
            await message.reply(
                "I couldn't retrieve that DOI paper right now.",
                mention_author=False,
                view=RetryView(lambda: self.handle(message)),
            )
