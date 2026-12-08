# Marvel Origins — Automated YouTube Shorts Pipeline

A fully automated Python pipeline that produces one **9:16 YouTube Short (45–55s)** per day introducing Marvel characters in **in-universe chronological order** (`Marvel Origins #N: <Character Name>`). Each episode is crafted in a consistent **layered paper-cut shadow-box art style** with 2.5D parallax, animated drop shadows, synced word-level captions, original voiceover narration, ambient background music, and scheduled YouTube uploading.

---

## Folder Structure

```text
MARVEL/
├── config.yaml              # STYLE_PREFIX, palette, model fallback, parallax/shadow/camera tuning
├── characters.json          # Ordered chronological list of Marvel characters
├── .env                     # API keys (copy from .env.example; never commit)
├── .env.example             # Template for GEMINI_API_KEY, ELEVENLABS_API_KEY, YOUTUBE_CLIENT_SECRETS_FILE
├── requirements.txt         # Python dependencies
├── main.py                  # Main orchestrator (caching, resume, memory management, batch scheduling)
├── cli.py                   # CLI entrypoint (scene-test, episode, batch)
├── src/
│   ├── config.py            # Config & .env loader
│   ├── utils.py             # Logging, retry/backoff, and Gemini model fallback
│   ├── script_gen.py        # Step 1: Original 6–8 scene lore script JSON via Gemini
│   ├── visual_gen.py        # Step 2: 9:16 paper-cut artwork (local DreamShaper-8 / Gemini fallback)
│   ├── layer_split.py       # Step 3: Depth Anything V2 + rembg + OpenCV inpainting -> 5 PNG layers
│   ├── voice_gen.py         # Step 4: Consistent TTS narration + word-level timestamps (Edge TTS / ElevenLabs)
│   ├── video_assemble.py    # Step 5: Streaming 2.5D shadow-box compositor, captions, BGM -> 1080x1920@30fps
│   └── uploader.py          # Step 6: YouTube Data API v3 upload, 7-day batch scheduler, dry-run & review gate
├── assets/
│   ├── music/               # Local royalty-free background music (.wav / .mp3)
│   ├── fonts/               # Optional custom paper-cut fonts
│   └── overlays/            # Optional texture overlays
├── scenes/                  # Cached raw images, depth maps, and 5 transparent PNG layers per scene
├── output/                  # Cached scripts, audio, timestamps, rendered MP4s, and upload previews/receipts
└── logs/                    # Pipeline execution logs
```

---

## Setup Steps

1. **System Prerequisites (macOS)**
   ```bash
   brew install python@3.12 ffmpeg
   ```
2. **Create Virtual Environment & Install Dependencies**
   ```bash
   /opt/homebrew/bin/python3.12 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   ```
3. **Configure Environment Variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   - `GEMINI_API_KEY` — Used for `script_gen` (with automatic fallback across `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`).
   - `ELEVENLABS_API_KEY` — Optional. If blank, `voice_gen` automatically uses free `edge-tts` (`en-US-AndrewNeural`) with word-level timestamps.
   - `YOUTUBE_CLIENT_SECRETS_FILE` — Path to your Google Cloud OAuth2 `client_secrets.json` (only needed when uploading).

---

## CLI Usage

- **Single-Scene Visual Test** (runs Steps 1, 2, 3, 5 on 1 scene):
  ```bash
  .venv/bin/python cli.py scene-test --character captain_america --scene 1
  ```
- **Render One Full Episode (Dry-Run, No Upload)**:
  ```bash
  .venv/bin/python cli.py episode --character peggy_carter --dry-run
  ```
- **Batch Render & 7-Day Schedule Preview (Dry-Run)**:
  ```bash
  .venv/bin/python cli.py batch --start-episode 1 --count 7
  ```
- **Live Upload After Manual Review**:
  ```bash
  .venv/bin/python cli.py batch --start-episode 1 --count 7 --upload
  ```
  The uploader always requires manual confirmation (`Type 'APPROVE'`) unless `--approved` is explicitly passed after reviewing the rendered videos.

---

## GitHub Actions Daily Automation

The workflow at `.github/workflows/daily_marvel_shorts.yml` runs every day at **14:00 UTC (7:30 PM IST)** (and supports manual `workflow_dispatch` runs). On each run it finds the next chronological episode in `characters.json` without an `output/<ep_id>/upload_receipt.json`, renders the Short, uploads it to YouTube, and commits `upload_receipt.json` back to the repository so progress is tracked automatically.

### Required GitHub Repository Secrets
In your GitHub repo **Settings → Secrets and variables → Actions**, add:
- `GEMINI_API_KEY` — Your Gemini API key for script generation
- `YOUTUBE_CLIENT_SECRETS_JSON` — Full JSON contents of your Google Cloud OAuth2 `client_secrets.json`
- `YOUTUBE_TOKEN_JSON` — Full JSON contents of `token.json` (generated after running one local OAuth login so Actions can refresh tokens headlessly)
- `ELEVENLABS_API_KEY` *(optional)* — Leave unset to use free `edge-tts`

---

## Adding New Characters

Append a new entry to `characters.json` in **in-universe chronological order**:

```json
{
  "episode": 11,
  "id": "ant_man",
  "name": "Ant-Man",
  "era": "2015 - Quantum Heist (Ant-Man)",
  "key_events": [
    "Scott Lang steals Hank Pym's shrinking suit",
    "Masters size manipulation and ant communication",
    "Defeats Darren Cross to protect the Pym Particle"
  ],
  "connects_to_next": "Soon after, Earth's mightiest heroes fracture over the Sokovia Accords."
}
```

Then run `.venv/bin/python cli.py episode --episode 11 --dry-run`!
