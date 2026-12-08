"""CLI entrypoint for marvel-shorts-automation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from main import run_batch, run_episode, run_next_daily, run_single_scene_prototype


def main() -> None:
    parser = argparse.ArgumentParser(description="Marvel Origins YouTube Shorts Automation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scene = sub.add_parser("scene-test", help="Run steps 1,2,3,5 on ONE scene only")
    p_scene.add_argument("--character", default="captain_america", help="Character ID from characters.json")
    p_scene.add_argument("--scene", type=int, default=1, help="Scene index (1-based)")
    p_scene.add_argument("--force", action="store_true", help="Ignore cache and regenerate")

    p_ep = sub.add_parser("episode", help="Run pipeline for one full character episode")
    p_ep.add_argument("--character", help="Character ID from characters.json")
    p_ep.add_argument("--episode", type=int, help="Episode number from characters.json")
    p_ep.add_argument("--dry-run", action="store_true", help="Stop before YouTube upload (default if --upload not set)")
    p_ep.add_argument("--upload", action="store_true", help="Upload to YouTube after manual review")
    p_ep.add_argument("--approved", action="store_true", help="Explicitly confirm manual review approval")
    p_ep.add_argument("--publish-at", help="Optional RFC3339 UTC publish time (YYYY-MM-DDTHH:MM:SSZ)")
    p_ep.add_argument("--force", action="store_true", help="Ignore cache and regenerate")

    p_batch = sub.add_parser("batch", help="Run and daily-schedule multiple chronological episodes (e.g. 7 days)")
    p_batch.add_argument("--start-episode", type=int, default=1, help="First episode number")
    p_batch.add_argument("--count", type=int, default=7, help="Number of episodes to queue (default 7)")
    p_batch.add_argument("--start-date", help="First publish date (YYYY-MM-DD, defaults to tomorrow UTC)")
    p_batch.add_argument("--upload", action="store_true", help="Upload to YouTube after manual review")
    p_batch.add_argument("--approved", action="store_true", help="Explicitly confirm manual review approval")
    p_batch.add_argument("--force", action="store_true", help="Ignore cache and regenerate")

    p_daily = sub.add_parser("daily-next", help="Render & upload the next un-uploaded chronological episode")
    p_daily.add_argument("--dry-run", action="store_true", help="Stop before YouTube upload")
    p_daily.add_argument("--approved", action="store_true", help="Confirm unattended upload approval")

    args = parser.parse_args()
    if args.command == "scene-test":
        res = run_single_scene_prototype(
            character_id=args.character,
            scene_index=args.scene,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "episode":
        dry_run = True if args.dry_run or not args.upload else False
        out = run_episode(
            character_id=args.character,
            episode=args.episode,
            dry_run=dry_run,
            approved=args.approved,
            publish_at=args.publish_at,
            force=args.force,
        )
        print(f"Episode complete: {out}")
    elif args.command == "batch":
        dry_run = not args.upload
        sdate = datetime.strptime(args.start_date, "%Y-%m-%d") if args.start_date else None
        res = run_batch(
            start_episode=args.start_episode,
            count=args.count,
            dry_run=dry_run,
            approved=args.approved,
            start_date=sdate,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "daily-next":
        res = run_next_daily(dry_run=args.dry_run, approved=args.approved)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
