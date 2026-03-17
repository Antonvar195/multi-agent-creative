from pathlib import Path
from typing import Dict, Tuple
from pydantic_settings import BaseSettings
from pydantic import field_validator
import json


class Settings(BaseSettings):
    GEMINI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    REPLICATE_API_TOKEN: str = ""
    SSL_VERIFY: bool = False
    OUTPUT_DIR: Path = Path("output")
    INPUT_DIR: Path = Path("input")
    SESSIONS_DIR: Path = Path("sessions")
    MAX_VARIATIONS: int = 5
    DEFAULT_LANGUAGE: str = "uk"
    FORMATS: Dict[str, Tuple[int, int]] = {
        "square": (1080, 1080),
        "story": (1080, 1920),
        "youtube": (1920, 1080),
    }

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}

    def model_post_init(self, __context) -> None:
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.INPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
