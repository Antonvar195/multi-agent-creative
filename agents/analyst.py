from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent
from models import AnalysisResult, Creative


class AnalystAgent(BaseAgent):
    def __init__(self, settings: Any) -> None:
        super().__init__(settings)
        prompt_path = Path(__file__).parent / "prompts" / "analyst.txt"
        self._prompt_template = prompt_path.read_text(encoding="utf-8")

    async def run(self, input_data: Dict) -> Dict:
        creatives: List[Creative] = input_data.get("creatives", [])
        find_winner: bool = input_data.get("find_winner", False)

        analyses: List[AnalysisResult] = []

        for creative in creatives:
            try:
                analysis = await self._analyze_creative(creative)
                analyses.append(analysis)
            except Exception as exc:
                self.log(f"Failed to analyze creative {creative.id}: {exc}")

        winner: Optional[AnalysisResult] = None
        if analyses:
            if find_winner:
                winner = self._pick_winner(creatives, analyses)
            else:
                winner = analyses[0]

        return {"analyses": analyses, "winner": winner}

    async def _analyze_creative(self, creative: Creative) -> AnalysisResult:
        self.log(f"Analyzing creative: {creative.id}")

        file_path = Path(creative.file_path)
        metrics_context = ""
        if creative.metrics:
            m = creative.metrics
            metrics_context = (
                f"\nМетрики: CTR={m.ctr}%, конверсії={m.conversions}, "
                f"покази={m.impressions}, переможець={m.winner}"
            )

        prompt = self._prompt_template + metrics_context

        if file_path.exists():
            image_data = file_path.read_bytes()
            mime_type = "image/png" if file_path.suffix.lower() == ".png" else "image/jpeg"
            raw = await self._call_gemini_with_image(prompt, image_data, mime_type)
        else:
            self.log(f"Image file not found: {file_path}, using text-only analysis")
            fallback_prompt = (
                prompt
                + f"\n\nКреатив: {creative.id}"
                + (f"\nОпис: {creative.description}" if creative.description else "")
            )
            raw = await self._call_gemini(fallback_prompt)

        parsed = self._parse_response(raw)

        return AnalysisResult(
            creative_id=creative.id,
            background_desc=parsed.get("background_desc", ""),
            text_elements=parsed.get("text_elements", []),
            colors=parsed.get("colors", []),
            cta=parsed.get("cta", ""),
            layout_style=parsed.get("layout_style", ""),
            winner_hypothesis=parsed.get("winner_hypothesis"),
        )

    def _parse_response(self, raw: str) -> Dict:
        # Strip markdown code fences if present
        cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Attempt to extract JSON object from the text
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        self.log("Could not parse JSON from analyst response, returning defaults")
        return {
            "background_desc": raw[:200],
            "text_elements": [],
            "colors": [],
            "cta": "",
            "layout_style": "",
            "winner_hypothesis": None,
        }

    def _pick_winner(
        self, creatives: List[Creative], analyses: List[AnalysisResult]
    ) -> AnalysisResult:
        # First look for explicit winner flag
        for creative, analysis in zip(creatives, analyses):
            if creative.metrics and creative.metrics.winner:
                return analysis

        # Then pick by highest CTR
        best_idx = 0
        best_ctr = -1.0
        for idx, creative in enumerate(creatives):
            if creative.metrics and creative.metrics.ctr > best_ctr:
                best_ctr = creative.metrics.ctr
                best_idx = idx

        return analyses[best_idx]
