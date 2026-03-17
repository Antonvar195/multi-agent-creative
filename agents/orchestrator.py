from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from agents.analyst import AnalystAgent
from agents.background_generator import BackgroundGeneratorAgent
from agents.compositor import CompositorAgent
from agents.copywriter import CopywriterAgent
from agents.layer_extractor import LayerExtractorAgent
from agents.subject_replacer import SubjectReplacerAgent
from models import (
    AnalysisResult,
    Brief,
    CopyVariant,
    GenerationRequest,
    GenerationResult,
)

import logging

logger = logging.getLogger("OrchestratorAgent")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


# Variation configs: (bg_type, subject_type, label)
VARIATION_CONFIGS = [
    ("color_shift", "keep_original", "A_colorshift"),
    ("new_scene", "keep_original", "B_newscene"),
    ("new_scene", "new_athlete", "C_newathlete"),
]

FORMATS = ["square", "story", "youtube"]


def _log(msg: str) -> None:
    logger.info("[OrchestratorAgent] %s", msg)


class OrchestratorAgent:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.analyst = AnalystAgent(settings)
        self.copywriter = CopywriterAgent(settings)
        self.layer_extractor = LayerExtractorAgent(settings)
        self.background_generator = BackgroundGeneratorAgent(settings)
        self.subject_replacer = SubjectReplacerAgent(settings)
        self.compositor = CompositorAgent(settings)

    async def run(self, request: GenerationRequest) -> GenerationResult:
        if request.mode == "analysis":
            return await self.run_analysis_mode(request)
        elif request.mode == "variation":
            return await self.run_variation_mode(request)
        elif request.mode == "direct":
            return await self.run_direct_mode(request)
        else:
            raise ValueError(f"Unknown mode: {request.mode}")

    # ------------------------------------------------------------------
    # Variation mode: 1 input image → 3 creative variations × 3 formats
    # ------------------------------------------------------------------
    async def run_variation_mode(self, request: GenerationRequest) -> GenerationResult:
        session_id = request.session_id or str(uuid.uuid4())
        session_dir = str(Path(self.settings.OUTPUT_DIR) / session_id)

        creative = request.creatives[0] if request.creatives else None

        _log(f"Variation mode: session={session_id}, image={creative.file_path if creative else 'none'}")

        # Step 1: LayerExtractor
        if creative and Path(creative.file_path).exists():
            _log("Step 1: LayerExtractor")
            try:
                layer_result = await self.layer_extractor.run(
                    {"image_path": creative.file_path, "session_dir": session_dir}
                )
                subject_path = layer_result["subject_path"]
                original_path = layer_result["original_path"]
            except Exception as exc:
                _log(f"LayerExtractor failed: {exc}. Using original image.")
                original_path = creative.file_path
                subject_path = creative.file_path
        else:
            _log("No input image — using empty paths.")
            original_path = ""
            subject_path = ""

        # Step 2: Analyst
        _log("Step 2: Analyst")
        if creative and Path(creative.file_path).exists():
            try:
                analyst_result = await self.analyst.run(
                    {"creatives": [creative], "find_winner": False}
                )
                analyses = analyst_result.get("analyses", [])
                base_analysis = analyses[0] if analyses else self._fallback_analysis(session_id)
            except Exception as exc:
                _log(f"Analyst failed: {exc}. Using fallback.")
                base_analysis = self._fallback_analysis(session_id)
                analyses = [base_analysis]
        else:
            base_analysis = self._fallback_analysis(session_id)
            analyses = [base_analysis]

        # Step 3: Copywriter — generate 3 copy variants
        _log("Step 3: Copywriter")
        variation_brief = Brief(
            text=request.brief.text + " (варіації існуючого стилю)",
            language=request.brief.language,
            tone=request.brief.tone,
            changes=request.brief.changes,
            count=3,
        )
        try:
            copy_result = await self.copywriter.run(
                {"analysis": base_analysis, "brief": variation_brief}
            )
            copy_variants = copy_result.get("variants", [])
        except Exception as exc:
            _log(f"Copywriter failed: {exc}. Using fallbacks.")
            copy_variants = self._fallback_copies(3)

        while len(copy_variants) < 3:
            copy_variants.append(self._fallback_copies(1)[0])

        # Step 4: Generate 3 variations sequentially (avoid Replicate rate limits)
        _log("Step 4: Generating 3 variations sequentially")
        output_files: List[str] = []

        for idx, (bg_type, subj_type, label) in enumerate(VARIATION_CONFIGS):
            copy = copy_variants[idx] if idx < len(copy_variants) else copy_variants[-1]
            try:
                files = await self._generate_variation(
                    session_id=session_id,
                    session_dir=session_dir,
                    variation_label=label,
                    variation_index=idx,
                    bg_type=bg_type,
                    subj_type=subj_type,
                    analysis=base_analysis,
                    brief=variation_brief,
                    copy=copy,
                    original_path=original_path,
                    subject_path=subject_path,
                )
                output_files.extend(files)
            except Exception as exc:
                _log(f"Variation {label} failed: {exc}")

        _log(f"Variation mode complete. Output files: {len(output_files)}")
        return GenerationResult(
            session_id=session_id,
            mode=request.mode,
            output_files=output_files,
            analyses=analyses,
            copies=copy_variants[:3],
            created_at=datetime.utcnow(),
        )

    # ------------------------------------------------------------------
    # Analysis mode: N images + metrics → winner → variations
    # ------------------------------------------------------------------
    async def run_analysis_mode(self, request: GenerationRequest) -> GenerationResult:
        session_id = request.session_id or str(uuid.uuid4())
        session_dir = str(Path(self.settings.OUTPUT_DIR) / session_id)

        _log(f"Analysis mode: session={session_id}, creatives={len(request.creatives)}")

        # Step 1: Analyst — find winner
        analyst_result = await self.analyst.run(
            {"creatives": request.creatives, "find_winner": True}
        )
        analyses: list[AnalysisResult] = analyst_result.get("analyses", [])
        winner: Optional[AnalysisResult] = analyst_result.get("winner")
        if not winner:
            winner = analyses[0] if analyses else self._fallback_analysis(session_id)

        # Find winner creative file
        winner_creative = None
        for c in request.creatives:
            if analyses and c.id == winner.creative_id:
                winner_creative = c
                break
        if not winner_creative and request.creatives:
            winner_creative = request.creatives[0]

        # Step 2: LayerExtractor on winner
        if winner_creative and Path(winner_creative.file_path).exists():
            try:
                layer_result = await self.layer_extractor.run(
                    {"image_path": winner_creative.file_path, "session_dir": session_dir}
                )
                subject_path = layer_result["subject_path"]
                original_path = layer_result["original_path"]
            except Exception as exc:
                _log(f"LayerExtractor failed: {exc}")
                original_path = winner_creative.file_path
                subject_path = winner_creative.file_path
        else:
            original_path = ""
            subject_path = ""

        # Step 3: Copywriter
        copy_result = await self.copywriter.run(
            {"analysis": winner, "brief": request.brief}
        )
        copy_variants = copy_result.get("variants", [])
        while len(copy_variants) < 3:
            copy_variants.append(self._fallback_copies(1)[0])

        # Step 4: Generate variations sequentially
        output_files: List[str] = []
        for idx, (bg_type, subj_type, label) in enumerate(VARIATION_CONFIGS):
            copy = copy_variants[idx] if idx < len(copy_variants) else copy_variants[-1]
            try:
                files = await self._generate_variation(
                    session_id=session_id,
                    session_dir=session_dir,
                    variation_label=label,
                    variation_index=idx,
                    bg_type=bg_type,
                    subj_type=subj_type,
                    analysis=winner,
                    brief=request.brief,
                    copy=copy,
                    original_path=original_path,
                    subject_path=subject_path,
                )
                output_files.extend(files)
            except Exception as exc:
                _log(f"Variation {label} failed: {exc}")

        return GenerationResult(
            session_id=session_id,
            mode=request.mode,
            output_files=output_files,
            analyses=analyses,
            copies=copy_variants[:3],
            created_at=datetime.utcnow(),
        )

    # ------------------------------------------------------------------
    # Direct mode: text prompt only → new creative
    # ------------------------------------------------------------------
    async def run_direct_mode(self, request: GenerationRequest) -> GenerationResult:
        session_id = request.session_id or str(uuid.uuid4())
        session_dir = str(Path(self.settings.OUTPUT_DIR) / session_id)

        _log(f"Direct mode: session={session_id}")

        placeholder_analysis = AnalysisResult(
            creative_id="direct",
            background_desc=request.brief.text,
            text_elements=[],
            colors=["#1A1A2E", "#E94560", "#0F3460"],
            cta="",
            layout_style="direct",
            winner_hypothesis=None,
        )

        # Copywriter
        copy_result = await self.copywriter.run(
            {"analysis": placeholder_analysis, "brief": request.brief}
        )
        copy_variants = copy_result.get("variants", [])
        while len(copy_variants) < 3:
            copy_variants.append(self._fallback_copies(1)[0])

        # For direct mode: BackgroundGenerator(new_scene) + SubjectReplacer(new_athlete)
        output_files: List[str] = []
        bg_types = ["new_scene", "sport_equipment", "abstract"]
        subj_types = ["new_athlete", "sport_equipment", "keep_original"]
        labels = ["A_newscene", "B_equipment", "C_abstract"]

        for idx, (bg_type, subj_type, label) in enumerate(zip(bg_types, subj_types, labels)):
            copy = copy_variants[idx] if idx < len(copy_variants) else copy_variants[-1]
            try:
                files = await self._generate_variation(
                    session_id=session_id,
                    session_dir=session_dir,
                    variation_label=label,
                    variation_index=idx,
                    bg_type=bg_type,
                    subj_type=subj_type,
                    analysis=placeholder_analysis,
                    brief=request.brief,
                    copy=copy,
                    original_path="",
                    subject_path="",
                )
                output_files.extend(files)
            except Exception as exc:
                _log(f"Direct variation {label} failed: {exc}")

        return GenerationResult(
            session_id=session_id,
            mode=request.mode,
            output_files=output_files,
            analyses=[placeholder_analysis],
            copies=copy_variants[:3],
            created_at=datetime.utcnow(),
        )

    # ------------------------------------------------------------------
    # Core variation generation: bg + subject + composite per format
    # ------------------------------------------------------------------
    async def _generate_variation(
        self,
        session_id: str,
        session_dir: str,
        variation_label: str,
        variation_index: int,
        bg_type: str,
        subj_type: str,
        analysis: AnalysisResult,
        brief: Brief,
        copy: CopyVariant,
        original_path: str,
        subject_path: str,
    ) -> List[str]:
        var_dir = str(Path(session_dir) / f"var_{variation_label}")
        Path(var_dir).mkdir(parents=True, exist_ok=True)

        _log(f"Variation {variation_label}: bg={bg_type}, subj={subj_type}")

        output_files: List[str] = []

        # 1. Generate backgrounds (one per format)
        try:
            bg_result = await self.background_generator.run(
                {
                    "analysis": analysis,
                    "brief": brief,
                    "session_dir": var_dir,
                    "variation_type": bg_type,
                }
            )
            bg_paths = bg_result.get("background_paths", [])
        except Exception as exc:
            _log(f"BackgroundGenerator failed for {variation_label}: {exc}")
            bg_paths = []

        # Map bg_paths list to format names
        bg_map: dict = {}
        for i, fmt in enumerate(FORMATS):
            if i < len(bg_paths):
                bg_map[fmt] = bg_paths[i]
            else:
                bg_map[fmt] = original_path or ""

        # 2. Generate/resize subject (one per format)
        effective_subject = subject_path if subject_path and Path(subject_path).exists() else original_path
        try:
            subj_result = await self.subject_replacer.run(
                {
                    "original_path": original_path,
                    "subject_path": effective_subject,
                    "replacement_type": subj_type,
                    "analysis": analysis,
                    "session_dir": var_dir,
                }
            )
            subj_map = subj_result.get("subject_paths", {})
        except Exception as exc:
            _log(f"SubjectReplacer failed for {variation_label}: {exc}")
            subj_map = {fmt: effective_subject for fmt in FORMATS}

        # 3. Composite each format
        for fmt in FORMATS:
            bg_path = bg_map.get(fmt, original_path or "")
            s_path = subj_map.get(fmt, effective_subject or "")
            out_file = str(Path(session_dir) / f"{fmt}_var{variation_index}_{variation_label}.png")

            try:
                comp_result = await self.compositor.run(
                    {
                        "background_path": bg_path,
                        "subject_path": s_path,
                        "copy": copy,
                        "colors": analysis.colors,
                        "format_name": fmt,
                        "output_path": out_file,
                        "variant_index": variation_index,
                    }
                )
                output_files.append(comp_result["output_path"])
                _log(f"Composed: {out_file}")
            except Exception as exc:
                _log(f"Compositor failed for {fmt}/{variation_label}: {exc}")

        return output_files

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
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

    def _fallback_copies(self, count: int) -> List[CopyVariant]:
        templates = [
            CopyVariant(
                headline="Змінись сьогодні",
                subheadline="Приєднуйся до найкращого спортзалу міста",
                cta="Записатись",
                tone="motivational",
            ),
            CopyVariant(
                headline="Твій час — зараз",
                subheadline="Тренуйся з кращими тренерами",
                cta="Спробувати",
                tone="energetic",
            ),
            CopyVariant(
                headline="Досягай більшого",
                subheadline="Сучасне обладнання та підтримка команди",
                cta="Дізнатись більше",
                tone="inspiring",
            ),
        ]
        result = []
        for i in range(count):
            result.append(templates[i % len(templates)])
        return result
