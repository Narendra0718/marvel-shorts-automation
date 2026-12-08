"""Configuration and environment loader for marvel-shorts-automation."""

from pathlib import Path
import os
import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict:
    """Load .env variables and config.yaml into a single config dictionary."""
    load_dotenv(PROJECT_ROOT / ".env")
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve relative paths against project root
    paths = cfg.setdefault("paths", {})
    for key in ("characters_file", "scenes_dir", "output_dir", "assets_dir", "logs_dir"):
        if key in paths:
            p = Path(paths[key])
            if not p.is_absolute():
                paths[key] = str(PROJECT_ROOT / p)

    return cfg


def get_api_key(env_name: str, required: bool = True) -> str:
    """Fetch an API key from environment variables (loaded from .env)."""
    val = os.getenv(env_name, "").strip()
    if required and not val:
        raise EnvironmentError(
            f"Missing required environment variable '{env_name}'. "
            f"Copy .env.example to .env and set {env_name}."
        )
    return val
