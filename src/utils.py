"""Shared logging, caching, retry, and Gemini model-fallback utilities."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")


def setup_logger(name: str, logs_dir: str | Path | None = None) -> logging.Logger:
    """Create a console + optional file logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if logs_dir:
        log_path = Path(logs_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any) -> Path:
    """Atomically write a JSON file, creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(p)
    return p


def is_retryable_or_busy(exc: Exception) -> bool:
    """Return True if an exception indicates rate-limit, busy, or transient server error."""
    msg = str(exc).lower()
    keywords = (
        "429",
        "503",
        "500",
        "resource exhausted",
        "quota",
        "rate limit",
        "overloaded",
        "busy",
        "temporarily unavailable",
        "timeout",
        "not found",
        "404",
        "unsupported",
    )
    return any(k in msg for k in keywords)


def call_with_model_fallback(
    models: Iterable[str],
    fn: Callable[[str], T],
    logger: logging.Logger,
    max_retries_per_model: int = 2,
    base_delay: float = 2.0,
) -> T:
    """Try each model in order; retry transient errors, then switch to next model if busy/unavailable."""
    last_exc: Exception | None = None
    for model in models:
        for attempt in range(1, max_retries_per_model + 1):
            try:
                logger.info("Calling model '%s' (attempt %d/%d)...", model, attempt, max_retries_per_model)
                return fn(model)
            except Exception as exc:
                last_exc = exc
                logger.warning("Model '%s' failed (attempt %d): %s", model, attempt, exc)
                if not is_retryable_or_busy(exc):
                    break
                if attempt < max_retries_per_model:
                    sleep_s = base_delay * (2 ** (attempt - 1))
                    logger.info("Retrying '%s' in %.1fs...", model, sleep_s)
                    time.sleep(sleep_s)
        logger.info("Switching from '%s' to next fallback model...", model)

    raise RuntimeError(f"All models failed. Last error: {last_exc}") from last_exc
