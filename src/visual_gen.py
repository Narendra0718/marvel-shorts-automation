"""Step 2: Generate 9:16 paper-cut scene artwork via Gemini / Imagen with STYLE_PREFIX."""

from __future__ import annotations

import io
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from google import genai
from google.genai import types

from src.config import get_api_key
from src.utils import call_with_model_fallback, save_json, setup_logger

_LOCAL_SD_PIPE = None


def _get_local_sd_pipe(model_id: str, use_lcm: bool = False, lcm_lora_id: str = ""):
    """Lazily load and cache local open-source Stable Diffusion pipeline on MPS/CPU."""
    global _LOCAL_SD_PIPE
    if _LOCAL_SD_PIPE is None:
        import torch
        from diffusers import DPMSolverMultistepScheduler, LCMScheduler, StableDiffusionPipeline

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        if device == "cpu" and use_lcm and lcm_lora_id:
            pipe.load_lora_weights(lcm_lora_id)
            pipe.fuse_lora()
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        else:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                algorithm_type="dpmsolver++",
                use_karras_sigmas=True,
            )
        pipe = pipe.to(device)
        pipe.enable_attention_slicing()
        _LOCAL_SD_PIPE = (pipe, device)
    return _LOCAL_SD_PIPE


def unload_local_sd_pipe() -> None:
    """Release the local Stable Diffusion pipeline from MPS/CPU memory before depth/video steps."""
    global _LOCAL_SD_PIPE
    if _LOCAL_SD_PIPE is not None:
        import gc
        import torch

        _LOCAL_SD_PIPE = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _generate_local_opensource(
    prompt: str,
    seed: int,
    cfg: dict[str, Any],
) -> Image.Image:
    """Generate a 9:16 image locally using an open-source Stable Diffusion model."""
    import torch

    vis_cfg = cfg["visual_gen"]
    model_id = vis_cfg.get("local_model_id", "Lykon/dreamshaper-8")
    use_lcm = bool(vis_cfg.get("use_lcm_on_cpu", True))
    lcm_lora_id = vis_cfg.get("lcm_lora_id", "latent-consistency/lcm-lora-sdv1-5")

    pipe, device = _get_local_sd_pipe(model_id, use_lcm=use_lcm, lcm_lora_id=lcm_lora_id)
    if device == "cpu" and use_lcm and lcm_lora_id:
        steps = int(vis_cfg.get("lcm_steps", 6))
        guidance = float(vis_cfg.get("lcm_guidance", 1.5))
    else:
        steps = int(vis_cfg.get("local_steps", 18))
        guidance = float(vis_cfg.get("local_guidance", 7.5))
    # SD 1.5 CLIP encoder has a 77-token limit; put Scene description first if prompt is long
    if "Scene:" in prompt and len(prompt.split()) > 55:
        scene_part = prompt.split("Scene:", 1)[1].strip()
        sd_prompt = (
            f"(intricate layered paper-cut cardstock illustration:1.2), full bleed, "
            f"{scene_part}, tactile construction paper layers, soft drop shadows, deep navy crimson gold palette"
        )
    else:
        sd_prompt = prompt

    gen = torch.Generator(device=device).manual_seed(int(seed))
    neg = (
        "text, letters, typography, watermark, logo, signature, blurry, low quality, "
        "deformed face, extra limbs, duplicate, two heads, multiple people, multiple shields, "
        "wooden frame, picture frame, shadow box border, table, blank silhouette, faceless"
    )
    out = pipe(
        prompt=sd_prompt,
        negative_prompt=neg,
        width=512,
        height=896,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=gen,
    )
    return out.images[0]


def _fit_vertical(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Center-crop and resize an image to exact target_w x target_h (9:16)."""
    src_w, src_h = img.size
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h

    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))

    return img.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")


def generate_image_from_prompt(
    prompt: str,
    seed: int,
    cfg: dict[str, Any],
    out_path: Path,
    force: bool = False,
) -> Path:
    """Generate a single image with model fallback and deterministic seed, saving to out_path."""
    logger = setup_logger("visual_gen", cfg["paths"].get("logs_dir"))
    if out_path.exists() and not force:
        logger.info("Using cached image at %s", out_path)
        return out_path

    api_key = get_api_key("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    vis_cfg = cfg["visual_gen"]
    models = vis_cfg["models"]
    aspect_ratio = vis_cfg.get("aspect_ratio", "9:16")
    target_w = int(vis_cfg.get("width", 1080))
    target_h = int(vis_cfg.get("height", 1920))

    def _invoke(model_name: str) -> Image.Image:
        if model_name == "local_dreamshaper8":
            return _generate_local_opensource(prompt, seed, cfg)

        if model_name == "pollinations_flux":
            encoded = urllib.parse.quote(prompt, safe="")
            url = (
                f"https://image.pollinations.ai/prompt/{encoded}"
                f"?width={target_w}&height={target_h}&seed={seed}&model=flux&nologo=true"
            )
            resp = requests.get(url, timeout=90)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content))

        if model_name.startswith("imagen"):
            result = client.models.generate_images(
                model=model_name,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio=aspect_ratio,
                    seed=seed,
                    output_mime_type="image/png",
                ),
            )
            if not result.generated_images:
                raise RuntimeError(f"Imagen returned no images for model {model_name}")
            raw_bytes = result.generated_images[0].image.image_bytes
            return Image.open(io.BytesIO(raw_bytes))

        # Gemini native multimodal image generation
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
            ),
        )
        cand = resp.candidates[0] if resp.candidates else None
        parts = cand.content.parts if cand and cand.content and cand.content.parts else []
        for part in parts:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                return Image.open(io.BytesIO(part.inline_data.data))
        raise RuntimeError(f"Model {model_name} returned no image inline_data")

    img = call_with_model_fallback(
        models=models,
        fn=_invoke,
        logger=logger,
        max_retries_per_model=2,
    )
    fitted = _fit_vertical(img, target_w, target_h)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fitted.save(out_path, format="PNG")
    logger.info("Saved scene image to %s", out_path)
    return out_path


def generate_scene_visual(
    episode_num: int,
    character_id: str,
    scene: dict[str, Any],
    cfg: dict[str, Any],
    force: bool = False,
) -> Path:
    """Generate the raw paper-cut artwork for one scene using STYLE_PREFIX + scene description."""
    ep_id = f"ep{episode_num:02d}_{character_id}"
    scene_idx = int(scene["scene_index"])
    scene_dir = Path(cfg["paths"]["scenes_dir"]) / ep_id / f"scene_{scene_idx:02d}"
    raw_path = scene_dir / "raw.png"

    style_prefix = cfg["STYLE_PREFIX"].strip()
    full_prompt = f"{style_prefix} Scene: {scene['visual_description'].strip()}"
    base_seed = int(cfg["visual_gen"].get("base_seed", 4200))
    seed = base_seed + episode_num * 100 + scene_idx

    save_json(
        scene_dir / "prompt.json",
        {
            "episode": episode_num,
            "character_id": character_id,
            "scene_index": scene_idx,
            "seed": seed,
            "prompt": full_prompt,
        },
    )
    return generate_image_from_prompt(full_prompt, seed, cfg, raw_path, force=force)
