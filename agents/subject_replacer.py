from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from agents.base import BaseAgent
from models import AnalysisResult


FORMATS = {
    "square": (1080, 1080),
    "story": (1080, 1920),
    "youtube": (1920, 1080),
}

FLUX_MODEL = "black-forest-labs/flux-1.1-pro"

FORMAT_ASPECT_RATIO = {
    "square": "1:1",
    "story": "9:16",
    "youtube": "16:9",
}


class SubjectReplacerAgent(BaseAgent):
    """Replaces or resizes the subject (foreground) for each format."""

    def __init__(self, settings: Any) -> None:
        super().__init__(settings)

    async def run(self, input_data: Dict) -> Dict:
        original_path: str = input_data["original_path"]
        subject_path: str = input_data.get("subject_path", original_path)
        replacement_type: str = input_data.get("replacement_type", "keep_original")
        analysis: AnalysisResult = input_data["analysis"]
        session_dir: str = input_data["session_dir"]

        session = Path(session_dir)
        session.mkdir(parents=True, exist_ok=True)

        self.log(f"SubjectReplacer: replacement_type={replacement_type}")

        subject_paths: Dict[str, str] = {}

        for fmt_name, (width, height) in FORMATS.items():
            out_path = str(session / f"subject_{fmt_name}.png")
            try:
                if replacement_type == "keep_original":
                    result_path = await self._resize_subject(subject_path, out_path, width, height)
                elif replacement_type == "new_athlete":
                    result_path = await self._generate_flux_subject(
                        analysis, "new_athlete", fmt_name, width, height, session, out_path
                    )
                elif replacement_type == "sport_equipment":
                    result_path = await self._generate_flux_subject(
                        analysis, "sport_equipment", fmt_name, width, height, session, out_path
                    )
                else:
                    result_path = await self._resize_subject(subject_path, out_path, width, height)
                subject_paths[fmt_name] = result_path
            except Exception as exc:
                self.log(f"SubjectReplacer failed for {fmt_name}: {exc}. Using original.")
                try:
                    fallback = await self._resize_subject(subject_path, out_path, width, height)
                    subject_paths[fmt_name] = fallback
                except Exception as fallback_exc:
                    self.log(f"Fallback resize also failed: {fallback_exc}")
                    subject_paths[fmt_name] = subject_path

        return {"subject_paths": subject_paths}

    async def _resize_subject(self, src_path: str, out_path: str, width: int, height: int) -> str:
        """Resize subject image to fit within format, preserving aspect ratio."""
        img = Image.open(src_path)
        # Keep aspect ratio, fit within target dimensions
        img.thumbnail((width, height), Image.LANCZOS)
        # Save with transparency if RGBA
        if img.mode == "RGBA":
            img.save(out_path, format="PNG")
        else:
            img.convert("RGBA").save(out_path, format="PNG")
        self.log(f"Resized subject to {img.size} for format ({width}x{height}): {out_path}")
        return out_path

    async def _generate_flux_subject(
        self,
        analysis: AnalysisResult,
        subject_type: str,
        fmt_name: str,
        width: int,
        height: int,
        session: Path,
        out_path: str,
    ) -> str:
        colors_str = ", ".join(analysis.colors[:2]) if analysis.colors else "dark blue, red"
        aspect_ratio = FORMAT_ASPECT_RATIO.get(fmt_name, "1:1")

        if subject_type == "new_athlete":
            prompt = (
                f"Professional gym athlete, smiling, sportswear, "
                f"{colors_str} accent colors, white background, photorealistic, "
                f"full body, fitness model, studio lighting, isolated"
            )
        elif subject_type == "sport_equipment":
            prompt = (
                f"Sports dumbbells and barbells, {colors_str} accent colors, "
                f"white background, studio lighting, photorealistic, "
                f"clean product shot, isolated"
            )
        else:
            prompt = f"Fitness subject, {colors_str} colors, white background, photorealistic"

        self.log(f"FLUX subject prompt for {fmt_name}: {prompt[:80]}...")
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

        self.log(f"FLUX subject URL for {fmt_name}: {output_url}")
        raw_path = str(session / f"subject_{fmt_name}_raw.png")
        self._download_image(output_url, raw_path)

        # Resize to exact dimensions
        img = Image.open(raw_path).convert("RGBA")
        img = img.resize((width, height), Image.LANCZOS)
        img.save(out_path, format="PNG")
        self.log(f"Saved FLUX subject: {out_path}")
        return out_path
