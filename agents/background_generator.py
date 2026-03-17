from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

from agents.base import BaseAgent
from models import AnalysisResult, Brief


FORMATS: Dict[str, Tuple[int, int]] = {
    "square": (1080, 1080),
    "story": (1080, 1920),
    "youtube": (1920, 1080),
}

FLUX_MODEL = "black-forest-labs/flux-1.1-pro"

# Aspect ratio strings accepted by Replicate FLUX 1.1 Pro
FORMAT_ASPECT_RATIO: Dict[str, str] = {
    "square": "1:1",
    "story": "9:16",
    "youtube": "16:9",
}


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        return (30, 30, 30)
    try:
        return tuple(int(hex_color[i: i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (30, 30, 30)


def _make_gradient(width: int, height: int, colors: List[str]) -> Image.Image:
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    color1 = _hex_to_rgb(colors[0]) if colors else (20, 20, 40)
    color2 = _hex_to_rgb(colors[1]) if len(colors) > 1 else (60, 60, 80)
    for y in range(height):
        ratio = y / height
        r = int(color1[0] + (color2[0] - color1[0]) * ratio)
        g = int(color1[1] + (color2[1] - color1[1]) * ratio)
        b = int(color1[2] + (color2[2] - color1[2]) * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    return img


class BackgroundGeneratorAgent(BaseAgent):
    """Generates background images for each format using PIL gradients or FLUX."""

    def __init__(self, settings: Any) -> None:
        super().__init__(settings)

    async def run(self, input_data: Dict) -> Dict:
        analysis: AnalysisResult = input_data["analysis"]
        brief: Brief = input_data.get("brief") or Brief(text="fitness gym ad")
        session_dir: str = input_data["session_dir"]
        variation_type: str = input_data.get("variation_type", "color_shift")

        session = Path(session_dir)
        session.mkdir(parents=True, exist_ok=True)

        self.log(f"BackgroundGenerator: variation_type={variation_type}")

        background_paths: List[str] = []

        for fmt_name, (width, height) in FORMATS.items():
            out_path = str(session / f"bg_{fmt_name}.png")
            try:
                if variation_type == "color_shift":
                    img = _make_gradient(width, height, analysis.colors)
                    img.save(out_path, format="PNG")
                    self.log(f"Generated gradient background {fmt_name}: {out_path}")
                else:
                    img = await self._generate_flux_background(
                        analysis, variation_type, fmt_name, width, height, out_path
                    )
                background_paths.append(out_path)
            except Exception as exc:
                self.log(f"Background generation failed for {fmt_name} ({variation_type}): {exc}. Falling back to gradient.")
                try:
                    img = _make_gradient(width, height, analysis.colors)
                    img.save(out_path, format="PNG")
                    background_paths.append(out_path)
                except Exception as fallback_exc:
                    self.log(f"Gradient fallback also failed: {fallback_exc}")

        return {"background_paths": background_paths}

    async def _generate_flux_background(
        self,
        analysis: AnalysisResult,
        variation_type: str,
        fmt_name: str,
        width: int,
        height: int,
        out_path: str,
    ) -> Image.Image:
        colors_str = ", ".join(analysis.colors[:3]) if analysis.colors else "dark blue, red"
        aspect_ratio = FORMAT_ASPECT_RATIO.get(fmt_name, "1:1")

        if variation_type == "new_scene":
            prompt = (
                f"Professional gym interior, modern fitness equipment, "
                f"{colors_str} color palette, photorealistic, no people, "
                f"high quality, cinematic lighting, wide angle"
            )
        elif variation_type == "sport_equipment":
            prompt = (
                f"Sports equipment flatlay, dumbbells, barbells, kettlebells, "
                f"{colors_str} accent colors, clean studio background, photorealistic, "
                f"top down view, professional photography"
            )
        elif variation_type == "abstract":
            prompt = (
                f"Abstract geometric background, {colors_str} colors, "
                f"dynamic shapes, suitable for fitness ad banner, "
                f"modern design, gradient, no text"
            )
        else:
            prompt = (
                f"Professional fitness background, {colors_str} colors, "
                f"high quality, no people, no text"
            )

        self.log(f"FLUX prompt for {fmt_name} ({variation_type}): {prompt[:80]}...")
        await asyncio.sleep(11)  # stay under 6 req/min rate limit

        output_url = self._run_replicate(
            FLUX_MODEL,
            {
                "prompt": prompt,
                "aspect_ratio": aspect_ratio,
                "output_format": "png",
                "output_quality": 90,
                "safety_tolerance": 2,
            },
        )

        self.log(f"FLUX output URL for {fmt_name}: {output_url}")
        self._download_image(output_url, out_path)
        self.log(f"Downloaded FLUX background: {out_path}")

        # Resize to exact format dimensions
        img = Image.open(out_path).convert("RGB")
        img = img.resize((width, height), Image.LANCZOS)
        img.save(out_path, format="PNG")
        return img
