#!/usr/bin/env python3
"""CLI runner for the creative generation system."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def build_request(args: argparse.Namespace):
    from models import Brief, Creative, GenerationRequest

    input_dir = Path(args.input)
    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    creatives = []

    if input_dir.exists():
        for img_file in sorted(input_dir.iterdir()):
            if img_file.suffix.lower() in image_extensions:
                creatives.append(
                    Creative(
                        id=img_file.stem,
                        file_path=str(img_file.resolve()),
                    )
                )

    brief_text = args.brief or "Створити рекламні креативи для мережі спортзалів"
    brief = Brief(
        text=brief_text,
        language=args.lang,
        tone="motivational",
        count=args.count,
    )

    return GenerationRequest(
        mode=args.mode,
        creatives=creatives,
        brief=brief,
    )


async def main(args: argparse.Namespace) -> None:
    from agents.orchestrator import OrchestratorAgent
    from config import settings

    request = build_request(args)

    print(f"Mode: {request.mode}")
    print(f"Creatives found: {len(request.creatives)}")
    print(f"Brief: {request.brief.text}")
    print(f"Variants: {request.brief.count}")
    print("Running pipeline...\n")

    orchestrator = OrchestratorAgent(settings)
    try:
        result = await orchestrator.run(request)
        print("=== RESULT ===")
        print(f"Session ID: {result.session_id}")
        print(f"Output files ({len(result.output_files)}):")
        for f in result.output_files:
            print(f"  {f}")
        print(f"\nAnalyses ({len(result.analyses)}):")
        for a in result.analyses:
            print(f"  [{a.creative_id}] {a.background_desc[:80]}")
        print(f"\nCopy variants ({len(result.copies)}):")
        for idx, c in enumerate(result.copies, 1):
            print(f"  {idx}. {c.headline} | {c.subheadline[:50]} | {c.cta}")
        print("\nDone!")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Creative Generation System — CLI Runner"
    )
    parser.add_argument(
        "--input",
        default="./input",
        help="Path to input folder with images (default: ./input)",
    )
    parser.add_argument(
        "--mode",
        choices=["analysis", "variation", "direct"],
        default="analysis",
        help="Generation mode (default: analysis)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help="Number of variants to generate (default: 3)",
    )
    parser.add_argument(
        "--lang",
        choices=["uk", "ru"],
        default="uk",
        help="Output language (default: uk)",
    )
    parser.add_argument(
        "--brief",
        default=None,
        help="Text brief for the generation (optional)",
    )

    args = parser.parse_args()
    asyncio.run(main(args))
