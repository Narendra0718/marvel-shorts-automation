"""Main orchestrator for marvel-shorts-automation."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import load_config
from src.layer_split import split_scene_layers
from src.script_gen import generate_script
from src.uploader import build_publish_schedule, upload_episode
from src.utils import load_json, setup_logger
from src.video_assemble import assemble_episode, render_single_scene_preview
from src.visual_gen import generate_scene_visual, unload_local_sd_pipe
from src.voice_gen import generate_voiceover


def get_character(cfg: dict[str, Any], character_id: str | None = None, episode: int | None = None) -> dict[str, Any]:
    """Look up a character entry from characters.json by id or episode number."""
    chars = load_json(cfg["paths"]["characters_file"])
    for c in chars:
        if character_id and c["id"] == character_id:
            return c
        if episode is not None and int(c["episode"]) == int(episode):
            return c
    raise ValueError(f"Character not found (id={character_id}, episode={episode})")


def run_single_scene_prototype(
    character_id: str = "captain_america",
    scene_index: int = 1,
    force: bool = False,
) -> dict[str, Any]:
    """Run steps 1, 2, 3, and 5 on ONE SCENE ONLY and return paths to layers, preview video, and screenshot."""
    cfg = load_config()
    logger = setup_logger("orchestrator", cfg["paths"].get("logs_dir"))
    char = get_character(cfg, character_id=character_id)
    ep_id = f"ep{char['episode']:02d}_{char['id']}"

    logger.info("=== Single-Scene Prototype: %s (Scene %d) ===", ep_id, scene_index)
    script = generate_script(char, cfg, force=force)
    scenes = script["scenes"]
    target_scene = next((s for s in scenes if int(s["scene_index"]) == scene_index), scenes[0])

    raw_path = generate_scene_visual(char["episode"], char["id"], target_scene, cfg, force=force)
    unload_local_sd_pipe()
    scene_dir = raw_path.parent
    seed = int(cfg["visual_gen"].get("base_seed", 4200)) + char["episode"] * 100 + int(target_scene["scene_index"])

    layers = split_scene_layers(
        scene_dir=scene_dir,
        cfg=cfg,
        scene_desc=target_scene["visual_description"],
        seed=seed,
        force=force,
    )

    out_dir = Path(cfg["paths"]["output_dir"]) / ep_id
    preview_mp4 = out_dir / f"scene_{int(target_scene['scene_index']):02d}_preview.mp4"
    screenshot_png = out_dir / f"scene_{int(target_scene['scene_index']):02d}_screenshot.png"
    render_single_scene_preview(
        scene_dir=scene_dir,
        duration=float(target_scene["duration"]),
        out_video_path=preview_mp4,
        out_screenshot_path=screenshot_png,
        cfg=cfg,
    )

    return {
        "episode_id": ep_id,
        "scene_dir": str(scene_dir),
        "raw_image": str(raw_path),
        "layers": [str(p) for p in layers],
        "preview_video": str(preview_mp4),
        "screenshot": str(screenshot_png),
        "script_scene": target_scene,
    }


def run_episode(
    character_id: str | None = None,
    episode: int | None = None,
    dry_run: bool = True,
    approved: bool = False,
    publish_at: str | None = None,
    force: bool = False,
) -> Path:
    """Run full pipeline (script -> voice -> visuals -> layers -> video -> optional upload) for one episode."""
    cfg = load_config()
    char = get_character(cfg, character_id=character_id, episode=episode)
    ep_id = f"ep{char['episode']:02d}_{char['id']}"

    script = generate_script(char, cfg, force=force)
    audio_path, word_timestamps, audio_duration = generate_voiceover(script, cfg, force=force)

    # Phase A: generate all scene images first, then free SD memory before depth/rembg
    raw_paths: list[Path] = []
    for scene in script["scenes"]:
        raw_paths.append(generate_scene_visual(char["episode"], char["id"], scene, cfg, force=force))
    unload_local_sd_pipe()

    scene_dirs: list[Path] = []
    for scene, raw_path in zip(script["scenes"], raw_paths):
        sdir = raw_path.parent
        seed = int(cfg["visual_gen"].get("base_seed", 4200)) + char["episode"] * 100 + int(scene["scene_index"])
        split_scene_layers(sdir, cfg, scene_desc=scene["visual_description"], seed=seed, force=force)
        scene_dirs.append(sdir)

    out_dir = Path(cfg["paths"]["output_dir"]) / ep_id
    out_mp4 = out_dir / f"{ep_id}.mp4"
    if out_mp4.exists() and not force:
        setup_logger("orchestrator", cfg["paths"].get("logs_dir")).info("Using cached video at %s", out_mp4)
    else:
        assemble_episode(
            script,
            scene_dirs,
            out_mp4,
            cfg,
            audio_path=audio_path,
            word_timestamps=word_timestamps,
            audio_duration=audio_duration,
        )

    upload_episode(
        char,
        out_mp4,
        script,
        cfg,
        publish_at=publish_at,
        dry_run=dry_run,
        approved=approved,
    )
    return out_mp4


def run_batch(
    start_episode: int = 1,
    count: int = 7,
    dry_run: bool = True,
    approved: bool = False,
    start_date: datetime | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Run and schedule up to `count` chronological episodes (default 7 days, 1 per day)."""
    cfg = load_config()
    chars = sorted(load_json(cfg["paths"]["characters_file"]), key=lambda c: int(c["episode"]))
    selected = [c for c in chars if int(c["episode"]) >= start_episode][:count]
    hour = int(cfg["uploader"].get("default_publish_hour_utc", 14))
    schedule = build_publish_schedule(len(selected), publish_hour_utc=hour, start_date=start_date)

    results: list[dict[str, Any]] = []
    for char, pub_at in zip(selected, schedule):
        out_mp4 = run_episode(
            character_id=char["id"],
            dry_run=dry_run,
            approved=approved,
            publish_at=pub_at,
            force=force,
        )
        results.append(
            {
                "episode": char["episode"],
                "id": char["id"],
                "video": str(out_mp4),
                "publish_at": pub_at,
                "dry_run": dry_run,
            }
        )
    return results


def _sync_remote_receipts(logger) -> None:
    """Pull latest upload_receipt.json commits from origin/main before picking the next episode."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return
    repo_dir = Path(__file__).resolve().parent
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "pull", "--ff-only", "origin", "main"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode == 0:
            logger.info("Synced local repo with origin/main before daily-next.")
        else:
            logger.warning("Could not fast-forward from origin/main: %s", res.stderr.strip() or res.stdout.strip())
    except Exception as exc:
        logger.warning("Skipping git sync before daily-next: %s", exc)


def run_next_daily(
    dry_run: bool = False,
    approved: bool = True,
) -> dict[str, Any]:
    """Find the next chronological episode without an upload_receipt.json, render if needed, and upload."""
    cfg = load_config()
    logger = setup_logger("orchestrator", cfg["paths"].get("logs_dir"))
    _sync_remote_receipts(logger)
    chars = sorted(load_json(cfg["paths"]["characters_file"]), key=lambda c: int(c["episode"]))
    out_root = Path(cfg["paths"]["output_dir"])

    for char in chars:
        ep_id = f"ep{int(char['episode']):02d}_{char['id']}"
        receipt = out_root / ep_id / "upload_receipt.json"
        if not receipt.exists():
            out_mp4 = run_episode(
                character_id=char["id"],
                dry_run=dry_run,
                approved=approved,
                publish_at=None,
                force=False,
            )
            return {
                "episode": char["episode"],
                "id": char["id"],
                "video": str(out_mp4),
                "dry_run": dry_run,
            }

    return {"status": "all_episodes_uploaded"}
