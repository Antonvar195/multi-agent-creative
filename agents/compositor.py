from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from agents.base import BaseAgent
from models import CopyVariant


FORMATS: Dict[str, Tuple[int, int]] = {
    "square": (1080, 1080),
    "story": (1080, 1920),
    "youtube": (1920, 1080),
}

FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        return (255, 80, 0)
    try:
        return tuple(int(hex_color[i: i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (255, 80, 0)


def _draw_text_centered_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    canvas_width: int,
    y: int,
    fill: Tuple[int, int, int] = (255, 255, 255),
    max_lines: int = 3,
) -> int:
    """Draw centered word-wrapped text; returns y position after last line."""
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        test = (current + " " + word).strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    lines = lines[:max_lines]

    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_w = bbox[2] - bbox[0]
        line_h = bbox[3] - bbox[1]
        x = (canvas_width - line_w) // 2
        draw.text((x, y), line, font=font, fill=fill)
        y += line_h + 8

    return y


class CompositorAgent(BaseAgent):
    """Composites background + subject + text into final ad using PIL."""

    def __init__(self, settings: Any) -> None:
        super().__init__(settings)

    async def run(self, input_data: Dict) -> Dict:
        background_path: str = input_data["background_path"]
        subject_path: str = input_data["subject_path"]
        copy: CopyVariant = input_data["copy"]
        colors: List[str] = input_data.get("colors", ["#1A1A2E", "#E94560"])
        format_name: str = input_data["format_name"]
        output_path: str = input_data["output_path"]
        variant_index: int = input_data.get("variant_index", 0)

        width, height = FORMATS.get(format_name, (1080, 1080))

        self.log(
            f"Compositor: format={format_name} ({width}x{height}), "
            f"variant={variant_index}, bg={background_path}"
        )

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # 1. Open and resize background
        if Path(background_path).exists():
            bg = Image.open(background_path).convert("RGB")
            bg = bg.resize((width, height), Image.LANCZOS)
        else:
            from agents.layout import _make_gradient
            bg = _make_gradient(width, height, colors)

        canvas = bg.copy().convert("RGBA")

        # 2. Open subject (RGBA), resize to ~60% of height, center horizontally
        #    position at 45% from top
        subject_placed = False
        if Path(subject_path).exists():
            try:
                subj = Image.open(subject_path).convert("RGBA")
                target_h = int(height * 0.60)
                ratio = target_h / subj.height
                target_w = int(subj.width * ratio)
                subj = subj.resize((target_w, target_h), Image.LANCZOS)

                subj_x = (width - target_w) // 2
                subj_y = int(height * 0.05)

                canvas.paste(subj, (subj_x, subj_y), mask=subj.split()[3])
                subject_placed = True
                self.log(f"Placed subject at ({subj_x}, {subj_y}), size ({target_w}x{target_h})")
            except Exception as exc:
                self.log(f"Subject placement failed: {exc}")

        # 3. Semi-transparent dark overlay at bottom 35%
        overlay_top = int(height * 0.65)
        overlay = Image.new("RGBA", (width, height - overlay_top), (0, 0, 0, 140))
        canvas.paste(overlay, (0, overlay_top), mask=overlay)

        # Convert to RGB for drawing
        result = canvas.convert("RGB")
        draw = ImageDraw.Draw(result)

        # 4. Draw text
        padding = int(width * 0.06)
        text_width = width - padding * 2

        # Font sizes relative to canvas height
        headline_size = max(36, height // 12)
        sub_size = max(24, height // 20)
        cta_size = max(22, height // 22)

        headline_font = _load_font(headline_size)
        sub_font = _load_font(sub_size)
        cta_font = _load_font(cta_size)

        current_y = overlay_top + int((height - overlay_top) * 0.05)

        # Headline
        current_y = _draw_text_centered_wrapped(
            draw, copy.headline, headline_font, text_width, width, current_y,
            fill=(255, 255, 255), max_lines=2
        )
        current_y += int(height * 0.01)

        # Subheadline
        current_y = _draw_text_centered_wrapped(
            draw, copy.subheadline, sub_font, text_width, width, current_y,
            fill=(220, 220, 220), max_lines=2
        )
        current_y += int(height * 0.02)

        # CTA button
        cta_bbox = draw.textbbox((0, 0), copy.cta, font=cta_font)
        cta_w = cta_bbox[2] - cta_bbox[0]
        cta_h = cta_bbox[3] - cta_bbox[1]

        btn_padding_x = int(width * 0.05)
        btn_padding_y = int(height * 0.015)
        btn_w = cta_w + btn_padding_x * 2
        btn_h = cta_h + btn_padding_y * 2

        btn_x = (width - btn_w) // 2
        btn_y = current_y

        accent_color = _hex_to_rgb(colors[0]) if colors else (255, 80, 0)
        # Use second color as accent if first is very dark
        if colors and len(colors) > 1:
            r, g, b = _hex_to_rgb(colors[0])
            if (r + g + b) < 100:
                accent_color = _hex_to_rgb(colors[1])

        draw.rounded_rectangle(
            [btn_x, btn_y, btn_x + btn_w, btn_y + btn_h],
            radius=int(btn_h * 0.35),
            fill=accent_color,
        )
        draw.text(
            (btn_x + btn_padding_x, btn_y + btn_padding_y),
            copy.cta,
            font=cta_font,
            fill=(255, 255, 255),
        )

        result.save(output_path, format="PNG")
        self.log(f"Compositor saved: {output_path}")

        return {"output_path": output_path}
