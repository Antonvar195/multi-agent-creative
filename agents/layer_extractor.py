from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from agents.base import BaseAgent


class LayerExtractorAgent(BaseAgent):
    """Separates input image into subject (foreground) and background layers."""

    BG_REMOVAL_MODEL = "lucataco/remove-bg:95fcc2a26d3899cd6c2691c900465aaeff466285a65c14638cc5f36f34befaf1"

    def __init__(self, settings: Any) -> None:
        super().__init__(settings)

    async def run(self, input_data: Dict) -> Dict:
        image_path: str = input_data["image_path"]
        session_dir: str = input_data["session_dir"]

        session = Path(session_dir)
        session.mkdir(parents=True, exist_ok=True)

        self.log(f"LayerExtractor: processing {image_path}")

        original_path = str(session / "original.png")
        subject_path = str(session / "subject.png")
        background_path = str(session / "background_extracted.png")
        mask_path = str(session / "mask.png")

        # Copy/convert original to session dir
        img_orig = Image.open(image_path).convert("RGB")
        img_orig.save(original_path, format="PNG")
        self.log(f"Saved original: {original_path}")

        # Attempt background removal via Replicate
        subject_downloaded = False
        try:
            self.log("Calling Replicate remove-bg model...")
            image_bytes = Path(image_path).read_bytes()
            suffix = Path(image_path).suffix.lower()
            mime = "image/png" if suffix == ".png" else "image/jpeg"
            b64 = base64.b64encode(image_bytes).decode("utf-8")
            data_uri = f"data:{mime};base64,{b64}"

            output_url = self._run_replicate(
                self.BG_REMOVAL_MODEL,
                {"image": data_uri},
            )
            self.log(f"remove-bg output URL: {output_url}")

            if output_url:
                self._download_image(output_url, subject_path)
                self.log(f"Downloaded subject (no-bg): {subject_path}")
                subject_downloaded = True
        except Exception as exc:
            self.log(f"remove-bg failed: {exc}. Falling back to original as subject.")

        if not subject_downloaded:
            # Fallback: use original as subject (no transparency)
            img_orig_rgba = Image.open(image_path).convert("RGBA")
            img_orig_rgba.save(subject_path, format="PNG")
            self.log(f"Fallback: saved original as subject: {subject_path}")

        # Generate background: fill transparent areas with blurred/averaged color
        try:
            subj = Image.open(subject_path).convert("RGBA")
            # Create white background and paste subject on it to get background
            white_bg = Image.new("RGBA", subj.size, (255, 255, 255, 255))
            # Where subject is transparent, white_bg shows — that's our "background"
            white_bg.paste(subj, (0, 0), mask=subj.split()[3])
            # Invert: fill where subject exists with solid color to reveal background
            bg_img = Image.new("RGB", subj.size, (240, 240, 240))
            # Extract alpha mask for the mask.png
            alpha = subj.split()[3]
            # Invert alpha to get background mask
            from PIL import ImageChops
            inv_alpha = ImageChops.invert(alpha)
            mask_img = inv_alpha.convert("L")
            mask_img.save(mask_path, format="PNG")
            self.log(f"Saved mask: {mask_path}")

            # For background: composite original under the subject hole
            orig_rgb = Image.open(original_path).convert("RGBA")
            # Where subject was removed (transparent in subject), show original
            bg_result = orig_rgb.copy()
            bg_result.paste(Image.new("RGBA", orig_rgb.size, (200, 200, 200, 255)), (0, 0), mask=alpha)
            bg_result.convert("RGB").save(background_path, format="PNG")
            self.log(f"Saved background: {background_path}")
        except Exception as exc:
            self.log(f"Background extraction failed: {exc}. Using original as background.")
            img_orig.save(background_path, format="PNG")
            mask_img = Image.new("L", img_orig.size, 128)
            mask_img.save(mask_path, format="PNG")

        return {
            "subject_path": subject_path,
            "background_path": background_path,
            "mask_path": mask_path,
            "original_path": original_path,
        }
