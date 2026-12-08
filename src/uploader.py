"""Step 6: YouTube Data API v3 uploader with daily & 7-day batch scheduling, dry-run, and manual review gate."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, get_api_key
from src.utils import load_json, save_json, setup_logger

YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]


def build_publish_schedule(
    count: int,
    publish_hour_utc: int = 14,
    start_date: datetime | None = None,
) -> list[str]:
    """Generate `count` daily RFC3339 UTC timestamps (e.g., for 7-day batch scheduling)."""
    base = start_date or (datetime.now(timezone.utc) + timedelta(days=1))
    base = base.replace(hour=publish_hour_utc, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
    return [(base + timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%SZ") for i in range(count)]


def build_upload_metadata(
    character: dict[str, Any],
    script_data: dict[str, Any],
    publish_at: str | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build YouTube Data API v3 videos.insert body."""
    ucfg = cfg["uploader"]
    ep_num = int(character["episode"])
    name = character["name"]
    title = f"Marvel Origins #{ep_num}: {name}"
    if "#Shorts" not in title:
        short_tag = "#Shorts"
    else:
        short_tag = ""

    description = (
        f"{title} ({character['era']})\n\n"
        f"{script_data.get('full_narration', '')}\n\n"
        f"Next in chronological order: {character['connects_to_next']}\n\n"
        f"#MarvelOrigins #MarvelLore {short_tag}"
    ).strip()

    tags = list(dict.fromkeys(ucfg.get("tags", []) + [name.replace(" ", ""), "MarvelOrigins", "Shorts"]))
    status: dict[str, Any] = {
        "privacyStatus": "private" if publish_at else ucfg.get("privacy_status", "private"),
        "selfDeclaredMadeForKids": False,
    }
    if publish_at:
        status["publishAt"] = publish_at

    return {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags,
            "categoryId": str(ucfg.get("category_id", "24")),
        },
        "status": status,
    }


def _get_youtube_service(client_secrets_file: str):
    """Authenticate via OAuth2 and return a YouTube Data API v3 resource."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    secrets_path = Path(client_secrets_file)
    if not secrets_path.is_absolute():
        secrets_path = PROJECT_ROOT / secrets_path
    if not secrets_path.exists():
        raise FileNotFoundError(
            f"YouTube OAuth client secrets file not found: {secrets_path}. "
            "Download it from Google Cloud Console and set YOUTUBE_CLIENT_SECRETS_FILE in .env."
        )

    token_path = PROJECT_ROOT / "token.json"
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPE)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), YOUTUBE_UPLOAD_SCOPE)
            creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("youtube", "v3", credentials=creds)


def upload_episode(
    character: dict[str, Any],
    video_path: Path,
    script_data: dict[str, Any],
    cfg: dict[str, Any],
    publish_at: str | None = None,
    dry_run: bool = True,
    approved: bool = False,
) -> dict[str, Any]:
    """Upload (or dry-run) one episode Short with mandatory manual review approval."""
    logger = setup_logger("uploader", cfg["paths"].get("logs_dir"))
    ep_id = f"ep{int(character['episode']):02d}_{character['id']}"
    out_dir = Path(cfg["paths"]["output_dir"]) / ep_id
    receipt_path = out_dir / "upload_receipt.json"

    if receipt_path.exists() and not dry_run:
        logger.info("Episode %s already uploaded (%s); skipping duplicate upload.", ep_id, receipt_path)
        return load_json(receipt_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Rendered video not found: {video_path}")

    body = build_upload_metadata(character, script_data, publish_at, cfg)

    if dry_run:
        preview = {
            "dry_run": True,
            "episode_id": ep_id,
            "video_path": str(video_path),
            "publish_at": publish_at,
            "metadata": body,
        }
        save_json(out_dir / "upload_preview.json", preview)
        logger.info("[DRY RUN] Saved upload preview for %s (publishAt=%s)", ep_id, publish_at)
        return preview

    # Mandatory manual review gate before any live upload
    if not approved:
        print(f"\n=== MANUAL REVIEW REQUIRED: {body['snippet']['title']} ===")
        print(f"Video: {video_path}")
        print(f"Scheduled publishAt: {publish_at or 'immediate (private)'}")
        ans = input("Type 'APPROVE' to upload to YouTube: ").strip()
        if ans != "APPROVE":
            raise PermissionError("Upload aborted: manual approval not granted.")

    from googleapiclient.http import MediaFileUpload

    secrets_file = get_api_key("YOUTUBE_CLIENT_SECRETS_FILE", required=False) or "client_secrets.json"
    youtube = _get_youtube_service(secrets_file)

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            logger.info("Upload progress for %s: %.1f%%", ep_id, status.progress() * 100)

    receipt = {
        "dry_run": False,
        "episode_id": ep_id,
        "youtube_video_id": response.get("id"),
        "publish_at": publish_at,
        "uploaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    save_json(receipt_path, receipt)
    logger.info("Uploaded %s -> https://youtube.com/shorts/%s", ep_id, response.get("id"))
    return receipt
