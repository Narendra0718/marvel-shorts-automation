"""Step 3: Split a scene image into 5 depth-ordered transparent PNG layers with inpainting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.utils import setup_logger
from src.visual_gen import generate_image_from_prompt

_DEPTH_PIPELINE = None


def _get_depth_pipeline(model_name: str):
    """Lazily load and cache the Depth Anything V2 HuggingFace pipeline."""
    global _DEPTH_PIPELINE
    if _DEPTH_PIPELINE is None:
        import torch
        from transformers import pipeline

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _DEPTH_PIPELINE = pipeline(
            task="depth-estimation",
            model=model_name,
            device=device,
        )
    return _DEPTH_PIPELINE


def _estimate_depth(rgb_pil: Image.Image, model_name: str) -> np.ndarray:
    """Return a normalized float32 depth map in [0, 1] where 1.0 is closest."""
    pipe = _get_depth_pipeline(model_name)
    out = pipe(rgb_pil)
    depth_img = out["depth"].resize(rgb_pil.size, Image.Resampling.BILINEAR)
    depth = np.asarray(depth_img, dtype=np.float32)
    d_min, d_max = float(depth.min()), float(depth.max())
    if d_max - d_min > 1e-6:
        depth = (depth - d_min) / (d_max - d_min)
    else:
        depth = np.zeros_like(depth)
    return depth


def _extract_character_alpha(rgb_pil: Image.Image) -> np.ndarray:
    """Use rembg on a center-cropped region (avoiding outer shadow-box frame) to extract the character."""
    from rembg import remove

    w, h = rgb_pil.size
    # Crop away the outer 18% border so rembg doesn't mistake the inner window for the subject
    x0, y0 = int(w * 0.18), int(h * 0.12)
    x1, y1 = int(w * 0.82), int(h * 0.88)
    crop = rgb_pil.crop((x0, y0, x1, y1))
    rgba_crop = remove(crop)
    crop_alpha = np.asarray(rgba_crop.split()[-1], dtype=np.uint8)

    full_alpha = np.zeros((h, w), dtype=np.uint8)
    full_alpha[y0:y1, x0:x1] = crop_alpha

    # If rembg still grabbed >45% of the full frame, keep only the central connected/bounded area
    if np.mean(full_alpha > 128) > 0.45:
        cx0, cy0 = int(w * 0.28), int(h * 0.28)
        cx1, cy1 = int(w * 0.72), int(h * 0.84)
        inner_crop = rgb_pil.crop((cx0, cy0, cx1, cy1))
        inner_rgba = remove(inner_crop)
        full_alpha.fill(0)
        full_alpha[cy0:cy1, cx0:cx1] = np.asarray(inner_rgba.split()[-1], dtype=np.uint8)

    return full_alpha


def _inpaint_layer(
    bgr: np.ndarray,
    occluded_mask: np.ndarray,
    radius: int = 7,
) -> np.ndarray:
    """Inpaint pixels covered by closer layers so parallax movement never reveals holes."""
    if not np.any(occluded_mask):
        return bgr
    mask_u8 = (occluded_mask > 0).astype(np.uint8) * 255
    # Dilate slightly so edge halos / parallax shifts don't expose un-inpainted seams
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
    return cv2.inpaint(bgr, mask_u8, radius, cv2.INPAINT_TELEA)


def _feather_alpha(mask_bool: np.ndarray, blur_ksize: int = 5) -> np.ndarray:
    """Convert a boolean mask into a soft uint8 alpha channel."""
    alpha = mask_bool.astype(np.float32) * 255.0
    if blur_ksize > 1:
        alpha = cv2.GaussianBlur(alpha, (blur_ksize, blur_ksize), 0)
    return np.clip(alpha, 0, 255).astype(np.uint8)


def split_scene_layers(
    scene_dir: Path,
    cfg: dict[str, Any],
    scene_desc: str = "",
    seed: int = 4200,
    force: bool = False,
) -> list[Path]:
    """Split raw.png into 5 transparent PNG layers (back to front) in scene_dir."""
    logger = setup_logger("layer_split", cfg["paths"].get("logs_dir"))
    split_cfg = cfg["layer_split"]
    layer_names = split_cfg["layer_names"]
    out_paths = [scene_dir / f"{name}.png" for name in layer_names]

    if all(p.exists() for p in out_paths) and not force:
        logger.info("Using cached 5 layers in %s", scene_dir)
        return out_paths

    mode = split_cfg.get("mode", "auto")
    if mode == "separate_layers":
        return _generate_separate_layers(scene_dir, scene_desc, seed, cfg, out_paths, force)

    raw_path = scene_dir / "raw.png"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing raw scene image: {raw_path}")

    pil_rgb = Image.open(raw_path).convert("RGB")
    w, h = pil_rgb.size
    bgr = cv2.cvtColor(np.asarray(pil_rgb), cv2.COLOR_RGB2BGR)

    logger.info("Estimating depth map for %s...", raw_path)
    depth = _estimate_depth(pil_rgb, split_cfg["depth_model"])
    depth_u8 = (depth * 255).astype(np.uint8)
    Image.fromarray(depth_u8).save(scene_dir / "depth.png")

    logger.info("Extracting character silhouette with rembg...")
    char_alpha = _extract_character_alpha(pil_rgb)
    char_mask = char_alpha > 128

    # Foreground frame: very nearest depth pixels outside the character,
    # or if minimal, also include subtle paper-cut vignette border elements at nearest depth.
    non_char = ~char_mask
    if np.any(non_char):
        fg_thresh = float(np.percentile(depth[non_char], 88))
        fg_mask = (depth >= fg_thresh) & non_char
        # Restrict foreground frame primarily to outer framing region or strong near objects
        yy, xx = np.ogrid[:h, :w]
        center_box = (
            (xx > w * 0.22) & (xx < w * 0.78) & (yy > h * 0.18) & (yy < h * 0.82)
        )
        fg_mask = fg_mask & (~center_box)
    else:
        fg_mask = np.zeros((h, w), dtype=bool)

    remaining = non_char & (~fg_mask)
    if np.any(remaining):
        q1 = float(np.percentile(depth[remaining], 33))
        q2 = float(np.percentile(depth[remaining], 68))
    else:
        q1, q2 = 0.33, 0.68

    far_bg_mask = remaining & (depth <= q1)
    mid_bg_mask = remaining & (depth > q1) & (depth <= q2)
    midground_mask = remaining & (depth > q2)

    radius = int(split_cfg.get("inpaint_radius", 7))

    # 1. Far background: full canvas, inpainted behind all closer layers
    far_bg_bgr = _inpaint_layer(bgr, ~far_bg_mask, radius=radius)
    far_bg_rgba = np.dstack([
        cv2.cvtColor(far_bg_bgr, cv2.COLOR_BGR2RGB),
        np.full((h, w), 255, dtype=np.uint8),
    ])

    # 2. Mid-background: visible mid_bg + inpainted behind midground/char/fg
    occ_by_near = midground_mask | char_mask | fg_mask
    mid_bg_bgr = _inpaint_layer(bgr, occ_by_near, radius=radius)
    mid_bg_region = mid_bg_mask | (occ_by_near & (depth > q1 * 0.85))
    mid_bg_rgba = np.dstack([
        cv2.cvtColor(mid_bg_bgr, cv2.COLOR_BGR2RGB),
        _feather_alpha(mid_bg_region, blur_ksize=5),
    ])

    # 3. Midground: visible midground + inpainted behind char/fg
    midground_bgr = _inpaint_layer(bgr, char_mask | fg_mask, radius=radius)
    midground_region = midground_mask | (char_mask & (depth > q2 * 0.85))
    midground_rgba = np.dstack([
        cv2.cvtColor(midground_bgr, cv2.COLOR_BGR2RGB),
        _feather_alpha(midground_region, blur_ksize=5),
    ])

    # 4. Character: clean rembg alpha
    char_rgba = np.dstack([
        np.asarray(pil_rgb),
        char_alpha,
    ])

    # 5. Foreground frame
    fg_rgba = np.dstack([
        np.asarray(pil_rgb),
        _feather_alpha(fg_mask, blur_ksize=7),
    ])

    layers_rgba = [far_bg_rgba, mid_bg_rgba, midground_rgba, char_rgba, fg_rgba]
    for path, arr in zip(out_paths, layers_rgba):
        Image.fromarray(arr, mode="RGBA").save(path, format="PNG")
        logger.info("Saved layer %s", path.name)

    return out_paths


def _generate_separate_layers(
    scene_dir: Path,
    scene_desc: str,
    seed: int,
    cfg: dict[str, Any],
    out_paths: list[Path],
    force: bool,
) -> list[Path]:
    """Alternative mode: generate each of the 5 layers separately and key out background."""
    from rembg import remove

    style_prefix = cfg["STYLE_PREFIX"].strip()
    layer_prompts = [
        f"{style_prefix} Far background sky and distant paper-cut horizon only, no character. Scene: {scene_desc}",
        f"{style_prefix} Mid-background paper-cut buildings or landscape silhouette isolated on solid white background, no character. Scene: {scene_desc}",
        f"{style_prefix} Midground paper-cut environment props isolated on solid white background, no character. Scene: {scene_desc}",
        f"{style_prefix} Centered hero character silhouette only, isolated on solid white background, full figure. Scene: {scene_desc}",
        f"{style_prefix} Foreground paper-cut frame border of torn paper edges, leaves, or debris around outer edges on solid white center. Scene: {scene_desc}",
    ]

    for idx, (prompt, out_path) in enumerate(zip(layer_prompts, out_paths)):
        tmp_path = scene_dir / f"_sep_{idx:02d}.png"
        generate_image_from_prompt(prompt, seed + idx * 10, cfg, tmp_path, force=force)
        img = Image.open(tmp_path).convert("RGBA")
        if idx == 0:
            img.save(out_path, format="PNG")
        else:
            cutout = remove(img.convert("RGB"))
            cutout.save(out_path, format="PNG")

    return out_paths
