from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from agents.base import BaseAgent
from models import AnalysisResult, Brief, CopyVariant


class CopywriterAgent(BaseAgent):
    def __init__(self, settings: Any) -> None:
        super().__init__(settings)
        prompt_path = Path(__file__).parent / "prompts" / "copywriter.txt"
        self._prompt_template = prompt_path.read_text(encoding="utf-8")

    async def run(self, input_data: Dict) -> Dict:
        analysis: AnalysisResult = input_data["analysis"]
        brief: Brief = input_data["brief"]

        self.log(f"Generating copy for creative: {analysis.creative_id}")

        analysis_summary = (
            f"Фон: {analysis.background_desc}. "
            f"Кольори: {', '.join(analysis.colors)}. "
            f"Поточний CTA: {analysis.cta}. "
            f"Стиль: {analysis.layout_style}."
        )
        if analysis.winner_hypothesis:
            analysis_summary += f" Гіпотеза: {analysis.winner_hypothesis}."

        prompt = (
            self._prompt_template
            .replace("{analysis}", analysis_summary)
            .replace("{brief}", brief.text)
            .replace("{language}", brief.language)
            .replace("{tone}", brief.tone)
            .replace("{count}", str(brief.count))
        )

        raw = await self._call_gemini(prompt)
        variants = self._parse_response(raw, brief.count)

        return {"variants": variants}

    def _parse_response(self, raw: str, expected_count: int) -> List[CopyVariant]:
        cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
        data: Dict = {}
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    pass

        variants_raw = data.get("variants", [])
        variants: List[CopyVariant] = []
        for item in variants_raw:
            try:
                variants.append(
                    CopyVariant(
                        headline=item.get("headline", ""),
                        subheadline=item.get("subheadline", ""),
                        cta=item.get("cta", ""),
                        tone=item.get("tone", "motivational"),
                    )
                )
            except Exception as exc:
                self.log(f"Skipping malformed variant: {exc}")

        if not variants:
            self.log("No variants parsed, returning placeholder")
            variants = [
                CopyVariant(
                    headline="Змінись сьогодні",
                    subheadline="Приєднуйся до найкращого спортзалу",
                    cta="Записатись",
                    tone="motivational",
                )
            ]

        return variants[:expected_count]
