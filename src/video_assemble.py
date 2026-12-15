"""Step 5: 2.5D shadow-box parallax compositor, drop shadows, overlays, and 1080x1920@30fps export."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils import setup_logger


def _transform_rgba(
    rgba: np.ndarray,
    scale: float,
    dx: float,
    dy: float,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Scale around canvas center and translate an RGBA float32/uint8 image."""
    cx, cy = out_w / 2.0, out_h / 2.0
    m = np.array(
        [
            [scale, 0.0, cx * (1.0 - scale) + dx],
            [0.0, scale, cy * (1.0 - scale) + dy],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        rgba,
        m,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def _composite_with_shadow(
    canvas_rgb: np.ndarray,
    layer_rgba: np.ndarray,
    shadow_dx: float,
    shadow_dy: float,
    shadow_blur: int,
    shadow_opacity: float,
) -> np.ndarray:
    """Render a soft offset drop shadow of layer_rgba onto canvas_rgb, then alpha-blend the layer."""
    h, w = canvas_rgb.shape[:2]
    alpha = layer_rgba[:, :, 3].astype(np.float32) / 255.0

    # Shift alpha for shadow
    m_shadow = np.array([[1.0, 0.0, shadow_dx], [0.0, 1.0, shadow_dy]], dtype=np.float32)
    shadow_alpha = cv2.warpAffine(
        alpha,
        m_shadow,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    ksize = shadow_blur if shadow_blur % 2 == 1 else shadow_blur + 1
    if ksize >= 3:
        shadow_alpha = cv2.GaussianBlur(shadow_alpha, (ksize, ksize), 0)
    shadow_alpha = np.clip(shadow_alpha * shadow_opacity, 0.0, 1.0)

    # Darken canvas by shadow
    out = canvas_rgb * (1.0 - shadow_alpha[:, :, None])

    # Alpha-blend layer RGB over shadowed canvas
    layer_rgb = layer_rgba[:, :, :3].astype(np.float32) / 255.0
    a3 = alpha[:, :, None]
    out = out * (1.0 - a3) + layer_rgb * a3
    return out


def _make_paper_grain(w: int, h: int, strength: float, seed: int = 7) -> np.ndarray:
    """Create a subtle paper fiber grain overlay in [-strength, +strength]."""
    rng = np.random.default_rng(seed)
    fine = rng.normal(0.0, 1.0, (h // 2, w // 2)).astype(np.float32)
    fine = cv2.resize(fine, (w, h), interpolation=cv2.INTER_LINEAR)
    fine = cv2.GaussianBlur(fine, (3, 3), 0)
    return fine * strength


def _make_vignette(w: int, h: int, strength: float) -> np.ndarray:
    """Create a radial vignette multiplier in [1 - strength, 1.0]."""
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = np.clip(x * x + y * y, 0.0, 1.5)
    vig = 1.0 - strength * np.clip((r2 - 0.35) / 1.15, 0.0, 1.0)
    return vig[:, :, None]


def _init_dust_particles(count: int, w: int, h: int, seed: int = 99) -> list[dict[str, float]]:
    """Initialize deterministic drifting dust specks."""
    rng = np.random.default_rng(seed)
    particles = []
    for _ in range(count):
        particles.append(
            {
                "x": float(rng.uniform(0, w)),
                "y": float(rng.uniform(0, h)),
                "vx": float(rng.uniform(-10.0, 14.0)),
                "vy": float(rng.uniform(-28.0, -8.0)),
                "radius": float(rng.uniform(1.5, 4.0)),
                "alpha": float(rng.uniform(0.18, 0.55)),
                "phase": float(rng.uniform(0, 2 * math.pi)),
            }
        )
    return particles


def _draw_dust(
    canvas_rgb: np.ndarray,
    particles: list[dict[str, float]],
    t: float,
    w: int,
    h: int,
) -> np.ndarray:
    """Draw soft warm-gold drifting dust particles onto float32 RGB canvas [0..1]."""
    overlay = np.zeros_like(canvas_rgb)
    for p in particles:
        px = int((p["x"] + p["vx"] * t) % w)
        py = int((p["y"] + p["vy"] * t) % h)
        twinkle = 0.65 + 0.35 * math.sin(t * 2.2 + p["phase"])
        val = p["alpha"] * twinkle
        # Warm gold/cream speck in RGB [0..1]
        color = (1.0 * val, 0.90 * val, 0.65 * val)
        cv2.circle(overlay, (px, py), max(1, int(p["radius"])), color, -1, lineType=cv2.LINE_AA)
    overlay = cv2.GaussianBlur(overlay, (5, 5), 0)
    return np.clip(canvas_rgb + overlay, 0.0, 1.0)


def _load_scene_layers(scene_dir: Path, layer_names: list[str], w: int, h: int) -> list[np.ndarray]:
    """Load the 5 PNG RGBA layers from scene_dir and ensure exact w x h size."""
    layers = []
    for name in layer_names:
        p = scene_dir / f"{name}.png"
        if not p.exists():
            raise FileNotFoundError(f"Missing layer PNG: {p}")
        img = Image.open(p).convert("RGBA")
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        layers.append(np.asarray(img, dtype=np.uint8))
    return layers


def render_scene_frames(
    scene_dir: Path,
    duration: float,
    cfg: dict[str, Any],
    direction: int = 1,
) -> list[np.ndarray]:
    """Render all RGB uint8 frames (1080x1920) for one shadow-box scene."""
    vcfg = cfg["video"]
    w = int(vcfg["width"])
    h = int(vcfg["height"])
    fps = int(vcfg["fps"])
    n_frames = max(1, int(round(duration * fps)))

    layer_names = cfg["layer_split"]["layer_names"]
    layers = _load_scene_layers(scene_dir, layer_names, w, h)

    scales = vcfg["parallax_scales"]
    shifts = vcfg["parallax_shifts_px"]
    base_sdx, base_sdy = vcfg["shadow_offset"]
    shadow_blur = int(vcfg["shadow_blur"])
    shadow_opacity = float(vcfg["shadow_opacity"])
    fg_blur = int(vcfg.get("fg_blur", 5))
    fg_sway = float(vcfg.get("fg_sway_px", 10))

    grain = _make_paper_grain(w, h, float(vcfg.get("paper_grain_strength", 0.06)))
    vignette = _make_vignette(w, h, float(vcfg.get("vignette_strength", 0.38)))
    particles = _init_dust_particles(int(vcfg.get("dust_particle_count", 35)), w, h)
    flicker_amp = float(vcfg.get("light_flicker_strength", 0.04))

    # Pre-blur foreground frame layer slightly for depth-of-field
    if fg_blur >= 3:
        k_fg = fg_blur if fg_blur % 2 == 1 else fg_blur + 1
        layers[-1] = cv2.GaussianBlur(layers[-1], (k_fg, k_fg), 0)

    frames: list[np.ndarray] = []
    for f_idx in range(n_frames):
        progress = f_idx / max(1, n_frames - 1)
        # Smooth ease-in-out progress
        eased = 0.5 - 0.5 * math.cos(math.pi * progress)
        t = f_idx / fps

        # Layer 0: far background
        s0 = 1.0 + (scales[0] - 1.0) * eased
        dx0 = direction * shifts[0] * (eased - 0.5)
        dy0 = -shifts[0] * 0.4 * eased
        l0 = _transform_rgba(layers[0], s0, dx0, dy0, w, h)
        canvas = l0[:, :, :3].astype(np.float32) / 255.0

        # Layers 1..4 with animated drop shadows
        for idx in range(1, len(layers)):
            s_i = 1.0 + (scales[idx] - 1.0) * eased
            dx_i = direction * shifts[idx] * (eased - 0.5)
            dy_i = -shifts[idx] * 0.4 * eased

            if idx == len(layers) - 1:
                # Gentle sway on foreground frame
                dx_i += fg_sway * math.sin(2.0 * math.pi * t / 4.5)
                dy_i += (fg_sway * 0.4) * math.cos(2.0 * math.pi * t / 5.5)

            transformed = _transform_rgba(layers[idx], s_i, dx_i, dy_i, w, h)
            sdx = base_sdx + 4.0 * direction * (eased - 0.5)
            sdy = base_sdy + 3.0 * math.sin(math.pi * eased)
            canvas = _composite_with_shadow(
                canvas,
                transformed,
                shadow_dx=sdx,
                shadow_dy=sdy,
                shadow_blur=shadow_blur,
                shadow_opacity=shadow_opacity,
            )

        # Atmospheric overlays: dust, light flicker, paper grain, vignette
        canvas = _draw_dust(canvas, particles, t, w, h)
        flicker = 1.0 + flicker_amp * (0.6 * math.sin(t * 3.1) + 0.4 * math.sin(t * 7.7))
        canvas = canvas * flicker
        canvas = canvas + grain[:, :, None]
        canvas = canvas * vignette
        frame_u8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
        frames.append(frame_u8)

    return frames


def _open_ffmpeg_writer(out_mp4: Path, fps: int, w: int, h: int) -> subprocess.Popen:
    """Open an ffmpeg process that accepts raw RGB24 frames on stdin."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        "18",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _close_ffmpeg_writer(proc: subprocess.Popen) -> None:
    """Close ffmpeg stdin and raise on non-zero exit."""
    assert proc.stdin is not None
    proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr}")


def _write_frames_ffmpeg(frames: list[np.ndarray], out_mp4: Path, fps: int, w: int, h: int) -> Path:
    """Pipe RGB frames directly to ffmpeg for fast H.264 MP4 encoding."""
    proc = _open_ffmpeg_writer(out_mp4, fps, w, h)
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    _close_ffmpeg_writer(proc)
    return out_mp4


def render_single_scene_preview(
    scene_dir: Path,
    duration: float,
    out_video_path: Path,
    out_screenshot_path: Path,
    cfg: dict[str, Any],
) -> tuple[Path, Path]:
    """Render one scene's shadow-box preview video + mid-scene screenshot."""
    logger = setup_logger("video_assemble", cfg["paths"].get("logs_dir"))
    vcfg = cfg["video"]
    w, h, fps = int(vcfg["width"]), int(vcfg["height"]), int(vcfg["fps"])

    logger.info("Rendering %s (%.1fs @ %dfps)...", scene_dir.name, duration, fps)
    frames = render_scene_frames(scene_dir, duration, cfg, direction=1)

    mid_idx = len(frames) // 2
    out_screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frames[mid_idx]).save(out_screenshot_path, format="PNG")
    logger.info("Saved screenshot to %s", out_screenshot_path)

    _write_frames_ffmpeg(frames, out_video_path, fps, w, h)
    logger.info("Saved preview video to %s", out_video_path)
    return out_video_path, out_screenshot_path


def _load_font(size: int, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bold display font across macOS and Linux, never falling back to tiny 10px bitmap."""
    project_fonts = sorted((Path(__file__).resolve().parent.parent / "assets" / "fonts").glob("*.ttf"))
    candidates = [str(p) for p in project_fonts]
    if serif:
        candidates += [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        ]
    candidates += [
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_intro_card(title: str, episode_num: int, duration: float, cfg: dict[str, Any]) -> list[np.ndarray]:
    """Render a paper-cut style episode intro card."""
    vcfg = cfg["video"]
    w, h, fps = int(vcfg["width"]), int(vcfg["height"]), int(vcfg["fps"])
    n_frames = max(1, int(round(duration * fps)))

    bg = Image.new("RGB", (w, h), (11, 19, 43))  # Deep navy #0B132B
    draw = ImageDraw.Draw(bg)

    # Gold border frame
    margin = 64
    draw.rectangle([margin, margin, w - margin, h - margin], outline=(212, 175, 55), width=6)
    draw.rectangle([margin + 18, margin + 18, w - margin - 18, h - margin - 18], outline=(178, 34, 34), width=3)

    font_lg = _load_font(78)
    font_sm = _load_font(46, serif=True)

    ep_label = f"MARVEL ORIGINS #{episode_num}"
    char_label = title.split(":", 1)[-1].strip().upper() if ":" in title else title.upper()

    draw.text((w // 2, h // 2 - 70), ep_label, fill=(212, 175, 55), font=font_sm, anchor="mm")
    draw.text((w // 2, h // 2 + 30), char_label, fill=(245, 240, 230), font=font_lg, anchor="mm")

    base_arr = np.asarray(bg, dtype=np.float32) / 255.0
    frames = []
    for i in range(n_frames):
        fade = min(1.0, i / max(1, int(0.3 * fps)))
        frame = np.clip(base_arr * fade * 255.0, 0, 255).astype(np.uint8)
        frames.append(frame)
    return frames


def _group_caption_chunks(words: list[dict[str, Any]], max_words: int = 4) -> list[dict[str, Any]]:
    """Group word timestamps into short 3-4 word caption phrases."""
    chunks: list[dict[str, Any]] = []
    for i in range(0, len(words), max_words):
        grp = words[i : i + max_words]
        if grp:
            chunks.append(
                {
                    "words": grp,
                    "start": grp[0]["start"],
                    "end": grp[-1]["end"],
                }
            )
    return chunks


def _draw_papercut_caption(
    frame_rgb: np.ndarray,
    chunk: dict[str, Any],
    t_rel: float,
    w: int,
    h: int,
) -> np.ndarray:
    """Draw bold, high-contrast paper-cut captions with backdrop pill and active-word gold highlight."""
    pil_img = Image.fromarray(frame_rgb).convert("RGBA")
    words = chunk["words"]
    texts = [wd["word"].upper() for wd in words]
    full_line = " ".join(texts)

    # Auto-fit font size so captions never clip off the 1080px edges
    tmp_draw = ImageDraw.Draw(pil_img)
    font_size = 60
    font = _load_font(font_size)
    while font_size > 38:
        font = _load_font(font_size)
        bbox = tmp_draw.textbbox((0, 0), full_line, font=font)
        if (bbox[2] - bbox[0]) <= (w - 140):
            break
        font_size -= 4

    bbox = tmp_draw.textbbox((0, 0), full_line, font=font)
    total_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    y_pos = int(h * 0.78)
    x_cursor = (w - total_w) // 2

    # Subtle pop-in scale offset based on chunk start
    age = max(0.0, t_rel - chunk["start"])
    y_bounce = int(-8 * math.exp(-age * 14.0))

    # Semi-transparent dark navy pill behind text for guaranteed readability
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)
    pad_x, pad_y = 32, 18
    pill_box = [
        x_cursor - pad_x,
        y_pos + y_bounce - pad_y,
        x_cursor + total_w + pad_x,
        y_pos + y_bounce + text_h + pad_y + 8,
    ]
    ov_draw.rounded_rectangle(pill_box, radius=18, fill=(10, 14, 28, 190), outline=(212, 175, 55, 150), width=3)
    pil_img = Image.alpha_composite(pil_img, overlay)

    draw = ImageDraw.Draw(pil_img)
    space_w = draw.textbbox((0, 0), " ", font=font)[2]
    for wd, txt in zip(words, texts):
        is_active = wd["start"] <= t_rel <= wd["end"] + 0.08
        color = (212, 175, 55, 255) if is_active else (250, 246, 238, 255)
        draw.text(
            (x_cursor, y_pos + y_bounce),
            txt,
            font=font,
            fill=color,
            stroke_width=4,
            stroke_fill=(10, 14, 28, 255),
        )
        wb = draw.textbbox((0, 0), txt, font=font)
        x_cursor += (wb[2] - wb[0]) + space_w

    return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def assemble_episode(
    script_data: dict[str, Any],
    scene_dirs: list[Path],
    out_video_path: Path,
    cfg: dict[str, Any],
    audio_path: Path | None = None,
    word_timestamps: list[dict[str, Any]] | None = None,
    audio_duration: float | None = None,
) -> Path:
    """Assemble full episode with intro card, scene transitions, synced captions, narration, and BGM."""
    logger = setup_logger("video_assemble", cfg["paths"].get("logs_dir"))
    vcfg = cfg["video"]
    w, h, fps = int(vcfg["width"]), int(vcfg["height"]), int(vcfg["fps"])
    trans_dur = float(vcfg.get("transition_duration", 0.35))
    trans_frames = max(1, int(round(trans_dur * fps)))
    intro_dur = float(vcfg.get("intro_card_duration", 1.5))

    # Scale scene durations so total scene body matches audio_duration cleanly
    raw_durs = [float(s["duration"]) for s in script_data["scenes"]]
    if audio_duration and audio_duration > 0:
        n_scenes = len(raw_durs)
        target_body = audio_duration + 0.5 + max(0, n_scenes - 1) * trans_dur
        scale_factor = target_body / max(1.0, sum(raw_durs))
        scaled_durs = [d * scale_factor for d in raw_durs]
    else:
        scaled_durs = raw_durs

    silent_path = out_video_path.with_name(out_video_path.stem + "_silent.mp4")
    proc = _open_ffmpeg_writer(silent_path, fps, w, h)
    assert proc.stdin is not None

    chunks = _group_caption_chunks(word_timestamps, max_words=4) if word_timestamps else []
    c_idx = 0
    written_idx = 0

    def _emit(frame: np.ndarray) -> None:
        nonlocal c_idx, written_idx
        t_rel = (written_idx / fps) - intro_dur
        if chunks and t_rel >= 0:
            while c_idx < len(chunks) and t_rel > chunks[c_idx]["end"] + 0.15:
                c_idx += 1
            if c_idx < len(chunks) and chunks[c_idx]["start"] - 0.05 <= t_rel <= chunks[c_idx]["end"] + 0.15:
                frame = _draw_papercut_caption(frame, chunks[c_idx], t_rel, w, h)
        proc.stdin.write(frame.tobytes())
        written_idx += 1

    intro_frames = _render_intro_card(script_data["title"], int(script_data["episode"]), intro_dur, cfg)
    tail_buf: list[np.ndarray] = []

    if len(intro_frames) > trans_frames:
        for fr in intro_frames[:-trans_frames]:
            _emit(fr)
        tail_buf = intro_frames[-trans_frames:]
    else:
        tail_buf = intro_frames

    for idx, (dur, sdir) in enumerate(zip(scaled_durs, scene_dirs)):
        logger.info("Rendering scene %d/%d (%s)...", idx + 1, len(scene_dirs), sdir.name)
        direction = 1 if idx % 2 == 0 else -1
        s_frames = render_scene_frames(sdir, dur, cfg, direction=direction)
        if tail_buf and len(s_frames) > trans_frames:
            n_mix = min(len(tail_buf), trans_frames)
            for k in range(n_mix):
                alpha = (k + 1) / (n_mix + 1)
                _emit(cv2.addWeighted(tail_buf[k], 1.0 - alpha, s_frames[k], alpha, 0.0))
            body = s_frames[n_mix:]
        else:
            for fr in tail_buf:
                _emit(fr)
            body = s_frames

        if idx < len(scene_dirs) - 1 and len(body) > trans_frames:
            for fr in body[:-trans_frames]:
                _emit(fr)
            tail_buf = body[-trans_frames:]
        else:
            for fr in body:
                _emit(fr)
            tail_buf = []

    for fr in tail_buf:
        _emit(fr)

    _close_ffmpeg_writer(proc)

    # Mux narration audio (delayed by intro_dur) + low-volume BGM
    music_dir = Path(cfg["paths"]["assets_dir"]) / "music"
    bgm_files = (
        sorted(list(music_dir.glob("*.mp3")) + list(music_dir.glob("*.wav")))
        if music_dir.exists()
        else []
    )
    delay_ms = int(round(intro_dur * 1000))

    if audio_path and audio_path.exists():
        if bgm_files:
            bgm_vol = float(vcfg.get("bgm_volume", 0.12))
            cmd = [
                "ffmpeg", "-y",
                "-i", str(silent_path),
                "-i", str(audio_path),
                "-stream_loop", "-1", "-i", str(bgm_files[0]),
                "-filter_complex",
                f"[1:a]adelay={delay_ms}|{delay_ms},volume=1.0[vo];"
                f"[2:a]volume={bgm_vol}[bg];"
                f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(out_video_path),
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-i", str(silent_path),
                "-i", str(audio_path),
                "-filter_complex", f"[1:a]adelay={delay_ms}|{delay_ms}[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(out_video_path),
            ]
        subprocess.run(cmd, check=True)
        silent_path.unlink(missing_ok=True)
    else:
        silent_path.replace(out_video_path)

    logger.info("Assembled episode video at %s", out_video_path)
    return out_video_path
