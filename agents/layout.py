from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from agents.base import BaseAgent
from models import CopyVariant


# Format definitions: (width, height)
FORMATS: Dict[str, Tuple[int, int]] = {
    "square": (1080, 1080),
    "story": (1080, 1920),
    "youtube": (1920, 1080),
}

# Font candidates (system fonts, tried in order)
FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) != 6:
        return (30, 30, 30)
    try:
        return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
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


def _draw_text_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    x: int,
    y: int,
    fill: Tuple[int, int, int] = (255, 255, 255),
) -> int:
    """Draw word-wrapped text; returns the y position after the last line."""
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

    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        bbox = draw.textbbox((0, 0), line, font=font)
        y += (bbox[3] - bbox[1]) + 8

    return y


def _compose_image(
    width: int,
    height: int,
    copy: CopyVariant,
    background_path: Optional[str],
    colors: List[str],
) -> Image.Image:
    # Background
    if background_path and Path(background_path).exists():
        bg = Image.open(background_path).convert("RGB")
        bg = bg.resize((width, height), Image.LANCZOS)
    else:
        bg = _make_gradient(width, height, colors)

    img = bg.copy()
    draw = ImageDraw.Draw(img)

    # Semi-transparent overlay on bottom 40%
    overlay_top = int(height * 0.60)
    overlay = Image.new("RGBA", (width, height - overlay_top), (0, 0, 0, 180))
    img.paste(overlay, (0, overlay_top), mask=overlay)

    # Text area padding
    padding = int(width * 0.06)
    text_width = width - padding * 2
    current_y = overlay_top + int((height - overlay_top) * 0.05)

    # Headline
    headline_size = max(36, int(width * 0.065))
    headline_font = _load_font(headline_size, bold=True)
    current_y = _draw_text_wrapped(
        draw, copy.headline, headline_font, text_width, padding, current_y
    )
    current_y += int(height * 0.01)

    # Subheadline
    sub_size = max(24, int(width * 0.038))
    sub_font = _load_font(sub_size)
    current_y = _draw_text_wrapped(
        draw,
        copy.subheadline,
        sub_font,
        text_width,
        padding,
        current_y,
        fill=(220, 220, 220),
    )
    current_y += int(height * 0.025)

    # CTA button
    cta_size = max(24, int(width * 0.038))
    cta_font = _load_font(cta_size, bold=True)
    cta_bbox = draw.textbbox((0, 0), copy.cta, font=cta_font)
    cta_w = cta_bbox[2] - cta_bbox[0]
    cta_h = cta_bbox[3] - cta_bbox[1]

    btn_padding_x = int(width * 0.04)
    btn_padding_y = int(height * 0.015)
    btn_w = cta_w + btn_padding_x * 2
    btn_h = cta_h + btn_padding_y * 2

    btn_x = padding
    btn_y = current_y

    accent_color = _hex_to_rgb(colors[0]) if colors else (255, 80, 0)

    # Draw rounded rectangle for CTA button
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

    return img


class LayoutAgent(BaseAgent):
    def __init__(self, settings: Any) -> None:
        super().__init__(settings)

    async def run(self, input_data: Dict) -> Dict:
        copy: CopyVariant = input_data["copy"]
        background_path: Optional[str] = input_data.get("background_path")
        colors: List[str] = input_data.get("colors", [])
        output_dir: str = input_data["output_dir"]
        session_id: str = input_data["session_id"]
        variant_index: int = input_data.get("variant_index", 0)

        session_output = Path(output_dir) / session_id
        session_output.mkdir(parents=True, exist_ok=True)

        created_files: List[str] = []

        for format_name, (width, height) in FORMATS.items():
            self.log(f"Composing {format_name} ({width}x{height}) variant {variant_index}")
            try:
                img = _compose_image(width, height, copy, background_path, colors)
                filename = f"{format_name}_variant{variant_index}.png"
                out_path = session_output / filename
                img.save(str(out_path), format="PNG")
                created_files.append(str(out_path))
                self.log(f"Saved: {out_path}")
            except Exception as exc:
                self.log(f"Failed to compose {format_name}: {exc}")

        return {"files": created_files}
