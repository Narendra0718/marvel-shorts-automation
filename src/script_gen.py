"""Step 1: Generate chronological Marvel Origins script & scene breakdown via Gemini."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from src.config import get_api_key
from src.utils import call_with_model_fallback, load_json, save_json, setup_logger


SCRIPT_SYSTEM_PROMPT = """You are an educational lore writer for a YouTube Shorts series called "Marvel Origins".
Write an original, engaging 45-55 second narration (approx 115-145 words) for one episode.

STRICT RULES:
- Use 100% original wording. NO copied dialogue, NO quotes from films, TV shows, or comics.
- Tone: vivid, clear, educational lore explainer for both newcomers and longtime fans.
- Structure MUST follow this exact arc:
  1. hook (approx 3 seconds, 1 punchy sentence)
  2. who they are
  3. origin
  4. key moment
  5. link to the next character
  6. teaser for the next episode
- Break the visual story into 6 to 8 scenes whose durations sum to 45-55 seconds.
- Each scene's visual_description MUST describe a static, layered 3D paper-cut cardstock
  composition featuring a clearly recognizable character with detailed face, hair, and costume
  made of textured cut paper layers (far background, midground, character, foreground frame),
  and NO text, NO logos, NO film clips.

Return ONLY valid JSON matching this schema:
{
  "episode": <int>,
  "character_id": "<str>",
  "title": "Marvel Origins #<N>: <Character Name>",
  "full_narration": "<str>",
  "total_duration": <float>,
  "scenes": [
    {
      "scene_index": 1,
      "beat": "hook|who_they_are|origin|key_moment|link_to_next|teaser",
      "duration": <float>,
      "narration_segment": "<str>",
      "visual_description": "<str>"
    }
  ]
}
"""


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON from model output, stripping markdown code fences if present."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    return json.loads(cleaned)


def generate_script(
    character: dict[str, Any],
    cfg: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Generate (or load from cache) the episode script JSON for a character."""
    logger = setup_logger("script_gen", cfg["paths"].get("logs_dir"))
    ep_id = f"ep{character['episode']:02d}_{character['id']}"
    cache_path = Path(cfg["paths"]["output_dir"]) / ep_id / "script.json"

    if cache_path.exists() and not force:
        logger.info("Using cached script at %s", cache_path)
        return load_json(cache_path)

    api_key = get_api_key("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    user_prompt = (
        f"Episode Number: {character['episode']}\n"
        f"Character Name: {character['name']}\n"
        f"Chronological Era: {character['era']}\n"
        f"Key Events:\n- " + "\n- ".join(character["key_events"]) + "\n"
        f"Connection to Next Character: {character['connects_to_next']}\n\n"
        "Generate the JSON script with 6 to 8 scenes now."
    )

    llm_cfg = cfg["llm"]
    models = llm_cfg["models"]
    temperature = float(llm_cfg.get("temperature", 0.7))
    max_retries = int(llm_cfg.get("max_retries_per_model", 2))

    def _invoke(model_name: str) -> dict[str, Any]:
        resp = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SCRIPT_SYSTEM_PROMPT,
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        data = _extract_json(resp.text)
        # Basic validation
        if not isinstance(data.get("scenes"), list) or not (6 <= len(data["scenes"]) <= 8):
            raise ValueError(f"Expected 6-8 scenes, got {len(data.get('scenes', []))}")
        data["episode"] = character["episode"]
        data["character_id"] = character["id"]
        data["title"] = f"Marvel Origins #{character['episode']}: {character['name']}"
        data["model_used"] = model_name
        return data

    script_data = call_with_model_fallback(
        models=models,
        fn=_invoke,
        logger=logger,
        max_retries_per_model=max_retries,
    )
    save_json(cache_path, script_data)
    logger.info("Saved script to %s", cache_path)
    return script_data
