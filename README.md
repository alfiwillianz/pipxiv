# Pipxiv

This bot watches messages for web links and dispatches them to modular handlers. The included arXiv module fetches metadata from the arXiv API, posts an embed with the title, abstract, authors, and buttons, then removes the original message.

## Local Setup

1. Create a virtual environment and install dependencies:

   ```sh
   python -m venv .venv
   . .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create a Discord application and bot, then enable the **Message Content Intent**.
3. Invite the bot from **OAuth2 → URL Generator** in the Developer Portal:

   - **Scopes:** `bot`
   - **Bot permissions:**
     - `View Channels` – see the channels where links are posted
     - `Send Messages` – post the paper embed
     - `Embed Links` – render the embed
     - `Attach Files` – attach the paper PDF
     - `Read Message History` – reply to and look up the original message
     - `Manage Messages` – delete the original link message
   - **Privileged Gateway Intents** (Bot tab): enable **Message Content Intent**, or the bot cannot read links.
4. Set `DISCORD_TOKEN` from `.env.example` in the bot's environment and run:

   ```sh
   python -m bot
   ```

Run those commands from this `pipxiv/` directory. With the existing Conda environment:

```sh
mamba activate bot
python -m bot
```

The embed includes the title, abstract, authors, publication date, and a 3-line structured TLDR (`Problem` / `Method` / `Key Result`). When a PDF is available (arXiv, IEEE, and DOIs via `scihub-cli`), `bot/tldr.py` extracts text with `pypdf`, chunks it with section awareness, retrieves top excerpts via BM25 across Problem/Method/Results facets, and sends them to the local **LFM3-1.7B** `llama-server` sidecar (Vulkan-accelerated via `/dev/dri/renderD128`, with `LLAMA_N_GPU_LAYERS=0` for CPU fallback). Papers without a PDF (Elsevier, or failed DOI/arXiv PDF fetches) fall back to the abstract. The **Open** button is a native Discord link button. The **Delete** button can be used only by the person who posted the original link or a member with `Manage Messages`.

Paper PDFs are cached under `PIPXIV_CACHE_DIR` and deleted after 14 days. DOI PDFs are downloaded with the `scihub-cli` package, which tries multiple sources (OpenAlex, Europe PMC, OpenAIRE, Unpaywall, arXiv, and Sci-Hub). Sci-Hub mirrors are discovered from Wikipedia (seeded with well-known domains, cached 6 hours) and passed to scihub-cli, which probes each candidate article-specifically and automatically switches to a working mirror when one is down (failing mirrors are blacklisted for 5 minutes). Set `SCIHUB_MIRROR` (comma-separated URLs) to pin an explicit mirror list instead. If every scihub-cli source fails, the bot falls back to Libgen via `doi-fetcher`, trying the `li`, `is`, `rs`, `st`, `bz`, `ad`, `cv`, `so`, and `vc` mirrors with auto-rotation: the last working mirror is preferred for an hour, and mirrors that fail are blacklisted for five minutes before being retried. PDF attachment is skipped if the source rejects the request or exceeds Discord's upload limit.

## Adding a module

Add a class under `bot/modules/` implementing the `WebModule` protocol:

```python
class ExampleModule:
    def matches(self, content: str) -> bool:
        return "example.com" in content

    async def handle(self, message: discord.Message) -> None:
        # Fetch metadata, send an embed, and delete the original message.
        ...
```

Register it in `bot/client.py` by adding an instance to `create_bot()` alongside `ArxivModule()`. Shared buttons and permission checks are in `bot/utils.py`.

## Docker Compose

Create `pipxiv/.env` from `.env.example`, set `DISCORD_TOKEN`, then run:

```sh
docker compose up --build -d
```

Stop it with:

```sh
docker compose down
```
