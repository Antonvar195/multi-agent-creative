from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from agents.analyst import AnalystAgent
from agents.copywriter import CopywriterAgent
from agents.layout import LayoutAgent
from models import (
    AnalysisResult,
    Brief,
    GenerationRequest,
    GenerationResult,
)


class OrchestratorAgent:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.analyst = AnalystAgent(settings)
        self.copywriter = CopywriterAgent(settings)
        self.layout = LayoutAgent(settings)

    async def run(self, request: GenerationRequest) -> GenerationResult:
        if request.mode == "analysis":
            return await self.run_analysis_mode(request)
        elif request.mode == "variation":
            return await self.run_variation_mode(request)
        elif request.mode == "direct":
            return await self.run_direct_mode(request)
        else:
            raise ValueError(f"Unknown mode: {request.mode}")

    async def run_analysis_mode(self, request: GenerationRequest) -> GenerationResult:
        session_id = request.session_id or str(uuid.uuid4())

        # Step 1: Analyst — analyze all creatives, find winner
        analyst_result = await self.analyst.run(
            {"creatives": request.creatives, "find_winner": True}
        )
        analyses: list[AnalysisResult] = analyst_result.get("analyses", [])
        winner: AnalysisResult | None = analyst_result.get("winner")

        if not winner:
            winner = analyses[0] if analyses else self._fallback_analysis(session_id)

        # Step 2: Copywriter — generate N copy variants based on winner
        copy_result = await self.copywriter.run(
            {"analysis": winner, "brief": request.brief}
        )
        copy_variants = copy_result.get("variants", [])

        # Step 3: Layout — render each copy variant
        output_files: list[str] = []
        for idx, copy in enumerate(copy_variants):
            layout_result = await self.layout.run(
                {
                    "copy": copy,
                    "background_path": request.creatives[0].file_path
                    if request.creatives
                    else None,
                    "colors": winner.colors,
                    "output_dir": str(self.settings.OUTPUT_DIR),
                    "session_id": session_id,
                    "variant_index": idx,
                }
            )
            output_files.extend(layout_result.get("files", []))

        return GenerationResult(
            session_id=session_id,
            mode=request.mode,
            output_files=output_files,
            analyses=analyses,
            copies=copy_variants,
            created_at=datetime.utcnow(),
        )

    async def run_variation_mode(self, request: GenerationRequest) -> GenerationResult:
        session_id = request.session_id or str(uuid.uuid4())

        creative = request.creatives[0] if request.creatives else None

        # Analyze the single creative
        if creative:
            analyst_result = await self.analyst.run(
                {"creatives": [creative], "find_winner": False}
            )
            analyses = analyst_result.get("analyses", [])
            base_analysis = analyses[0] if analyses else self._fallback_analysis(session_id)
        else:
            base_analysis = self._fallback_analysis(session_id)
            analyses = [base_analysis]

        # Generate variations
        variation_brief = Brief(
            text=request.brief.text + " (варіації існуючого стилю)",
            language=request.brief.language,
            tone=request.brief.tone,
            changes=request.brief.changes,
            count=request.brief.count,
        )
        copy_result = await self.copywriter.run(
            {"analysis": base_analysis, "brief": variation_brief}
        )
        copy_variants = copy_result.get("variants", [])

        output_files: list[str] = []
        for idx, copy in enumerate(copy_variants):
            layout_result = await self.layout.run(
                {
                    "copy": copy,
                    "background_path": creative.file_path if creative else None,
                    "colors": base_analysis.colors,
                    "output_dir": str(self.settings.OUTPUT_DIR),
                    "session_id": session_id,
                    "variant_index": idx,
                }
            )
            output_files.extend(layout_result.get("files", []))

        return GenerationResult(
            session_id=session_id,
            mode=request.mode,
            output_files=output_files,
            analyses=analyses,
            copies=copy_variants,
            created_at=datetime.utcnow(),
        )

    async def run_direct_mode(self, request: GenerationRequest) -> GenerationResult:
        session_id = request.session_id or str(uuid.uuid4())

        # Skip analyst — use brief text directly as analysis context
        placeholder_analysis = AnalysisResult(
            creative_id="direct",
            background_desc=request.brief.text,
            text_elements=[],
            colors=["#1A1A2E", "#E94560", "#0F3460"],
            cta="",
            layout_style="direct",
            winner_hypothesis=None,
        )

        copy_result = await self.copywriter.run(
            {"analysis": placeholder_analysis, "brief": request.brief}
        )
        copy_variants = copy_result.get("variants", [])

        output_files: list[str] = []
        for idx, copy in enumerate(copy_variants):
            layout_result = await self.layout.run(
                {
                    "copy": copy,
                    "background_path": request.creatives[0].file_path
                    if request.creatives
                    else None,
                    "colors": placeholder_analysis.colors,
                    "output_dir": str(self.settings.OUTPUT_DIR),
                    "session_id": session_id,
                    "variant_index": idx,
                }
            )
            output_files.extend(layout_result.get("files", []))

        return GenerationResult(
            session_id=session_id,
            mode=request.mode,
            output_files=output_files,
            analyses=[placeholder_analysis],
            copies=copy_variants,
            created_at=datetime.utcnow(),
        )

    def _fallback_analysis(self, creative_id: str) -> AnalysisResult:
        return AnalysisResult(
            creative_id=creative_id,
            background_desc="Темний динамічний фон",
            text_elements=["Заголовок", "Підзаголовок", "CTA"],
            colors=["#1A1A2E", "#E94560", "#16213E"],
            cta="Записатись",
            layout_style="текст знизу, зображення зверху",
            winner_hypothesis=None,
        )
