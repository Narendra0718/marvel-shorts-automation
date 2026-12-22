"""Step 4: Consistent TTS narration with word-level timestamps (ElevenLabs or Edge TTS)."""

from __future__ import annotations

import asyncio
import base64
import subprocess
import time
from pathlib import Path
from typing import Any

import edge_tts
import requests

from src.config import get_api_key
from src.utils import load_json, save_json, setup_logger


def _probe_duration(audio_path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


async def _run_edge_tts(
    text: str,
    voice: str,
    rate: str,
    out_mp3: Path,
) -> list[dict[str, Any]]:
    """Synthesize MP3 via Edge TTS and collect word-level timestamps."""
    communicate = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    words: list[dict[str, Any]] = []
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with out_mp3.open("wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                dur_s = chunk["duration"] / 10_000_000.0
                words.append(
                    {
                        "word": chunk["text"],
                        "start": round(start_s, 3),
                        "end": round(start_s + dur_s, 3),
                    }
                )
    return words


def _run_elevenlabs(
    text: str,
    voice_id: str,
    model_id: str,
    stability: float,
    similarity_boost: float,
    api_key: str,
    out_mp3: Path,
) -> list[dict[str, Any]]:
    """Synthesize MP3 via ElevenLabs with-timestamps endpoint and group characters into words."""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps"
    headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity_boost,
        },
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    audio_bytes = base64.b64decode(data["audio_base64"])
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_mp3.write_bytes(audio_bytes)

    align = data.get("alignment", {})
    chars = align.get("characters", [])
    starts = align.get("character_start_times_seconds", [])
    ends = align.get("character_end_times_seconds", [])

    words: list[dict[str, Any]] = []
    buf = ""
    w_start: float | None = None
    w_end = 0.0
    for ch, s, e in zip(chars, starts, ends):
        if ch.isspace():
            if buf:
                words.append({"word": buf, "start": round(w_start or 0.0, 3), "end": round(w_end, 3)})
                buf = ""
                w_start = None
        else:
            if w_start is None:
                w_start = float(s)
            buf += ch
            w_end = float(e)
    if buf:
        words.append({"word": buf, "start": round(w_start or 0.0, 3), "end": round(w_end, 3)})
    return words


def _synthesize_edge_tts_with_retry(
    text: str,
    primary_voice: str,
    rate: str,
    out_mp3: Path,
    logger: Any,
    attempts_per_voice: int = 3,
) -> list[dict[str, Any]]:
    """Run Edge TTS with retries and fallback voices to handle transient 1006/rate-limit errors."""
    fallback_voices = [primary_voice, "en-US-GuyNeural", "en-US-ChristopherNeural", "en-US-EricNeural"]
    voices = list(dict.fromkeys(v for v in fallback_voices if v))
    last_exc: Exception | None = None

    for voice in voices:
        for attempt in range(1, attempts_per_voice + 1):
            try:
                logger.info(
                    "Synthesizing voiceover via Edge TTS (voice=%s, attempt %d/%d)...",
                    voice,
                    attempt,
                    attempts_per_voice,
                )
                words = asyncio.run(_run_edge_tts(text, voice, rate, out_mp3))
                if out_mp3.exists() and out_mp3.stat().st_size > 0:
                    return words
                raise RuntimeError(f"Edge TTS produced empty audio file for voice={voice}")
            except Exception as exc:
                last_exc = exc
                if out_mp3.exists():
                    out_mp3.unlink(missing_ok=True)
                logger.warning(
                    "Edge TTS failed (voice=%s, attempt %d/%d): %s",
                    voice,
                    attempt,
                    attempts_per_voice,
                    exc,
                )
                if attempt < attempts_per_voice:
                    time.sleep(3 * attempt)

    raise RuntimeError(f"Edge TTS failed across all voices {voices}: {last_exc}") from last_exc


def generate_voiceover(
    script_data: dict[str, Any],
    cfg: dict[str, Any],
    force: bool = False,
) -> tuple[Path, list[dict[str, Any]], float]:
    """Generate (or load cached) narration MP3, word timestamps, and audio duration."""
    logger = setup_logger("voice_gen", cfg["paths"].get("logs_dir"))
    ep_id = f"ep{int(script_data['episode']):02d}_{script_data['character_id']}"
    out_dir = Path(cfg["paths"]["output_dir"]) / ep_id
    audio_path = out_dir / "narration.mp3"
    ts_path = out_dir / "timestamps.json"

    if audio_path.exists() and ts_path.exists() and not force:
        logger.info("Using cached voiceover at %s", audio_path)
        ts_data = load_json(ts_path)
        return audio_path, ts_data["words"], float(ts_data["duration"])

    text = script_data["full_narration"].strip()
    vcfg = cfg["voice_gen"]
    provider = vcfg.get("provider", "auto")
    el_key = get_api_key("ELEVENLABS_API_KEY", required=False)

    if provider == "elevenlabs" or (provider == "auto" and el_key):
        if not el_key:
            raise EnvironmentError("ELEVENLABS_API_KEY is required when voice_gen.provider='elevenlabs'")
        logger.info("Synthesizing voiceover via ElevenLabs (voice=%s)...", vcfg["voice_id"])
        words = _run_elevenlabs(
            text=text,
            voice_id=vcfg["voice_id"],
            model_id=vcfg.get("model_id", "eleven_multilingual_v2"),
            stability=float(vcfg.get("stability", 0.55)),
            similarity_boost=float(vcfg.get("similarity_boost", 0.80)),
            api_key=el_key,
            out_mp3=audio_path,
        )
    else:
        edge_voice = vcfg.get("edge_voice", "en-US-AndrewNeural")
        edge_rate = vcfg.get("edge_rate", "+0%")
        words = _synthesize_edge_tts_with_retry(text, edge_voice, edge_rate, audio_path, logger)

    duration = _probe_duration(audio_path)
    save_json(ts_path, {"duration": duration, "words": words})
    logger.info("Saved voiceover (%.2fs, %d words) to %s", duration, len(words), audio_path)
    return audio_path, words, duration
