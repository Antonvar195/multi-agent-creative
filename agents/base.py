from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import google.generativeai as genai


class BaseAgent(ABC):
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.logger = logging.getLogger(self.__class__.__name__)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        )

    @abstractmethod
    async def run(self, input_data: dict) -> dict:
        pass

    def log(self, message: str) -> None:
        timestamp = datetime.utcnow().isoformat()
        self.logger.info("[%s] %s: %s", timestamp, self.__class__.__name__, message)

    async def _call_gemini(
        self, prompt: str, model: str = "gemini-3-flash-preview"
    ) -> str:
        try:
            genai.configure(api_key=self.settings.GEMINI_API_KEY)
            gemini_model = genai.GenerativeModel(model)
            response = gemini_model.generate_content(prompt)
            return response.text
        except Exception as exc:
            self.log(f"Gemini API error: {exc}")
            raise

    async def _call_gemini_with_image(
        self,
        prompt: str,
        image_data: bytes,
        mime_type: str = "image/jpeg",
        model: str = "gemini-3-flash-preview",
    ) -> str:
        try:
            genai.configure(api_key=self.settings.GEMINI_API_KEY)
            gemini_model = genai.GenerativeModel(model)
            image_part = {"mime_type": mime_type, "data": image_data}
            response = gemini_model.generate_content([prompt, image_part])
            return response.text
        except Exception as exc:
            self.log(f"Gemini API (image) error: {exc}")
            raise

    def _download_image(self, url: str, path: str) -> str:
        """Download image from URL to local path, SSL verify disabled."""
        import httpx
        r = httpx.get(url, verify=False, timeout=60)
        r.raise_for_status()
        with open(path, 'wb') as f:
            f.write(r.content)
        return path

    def _run_replicate(self, model: str, input_params: dict) -> str:
        """Run Replicate model, return output URL."""
        import replicate
        from replicate.helpers import FileOutput
        client = replicate.Client(api_token=self.settings.REPLICATE_API_TOKEN)
        output = client.run(model, input=input_params)
        # FileOutput has a .url attribute — return it directly
        if isinstance(output, FileOutput):
            return output.url
        # List of FileOutput (e.g. image-to-image models)
        if isinstance(output, list):
            if output and isinstance(output[0], FileOutput):
                return output[0].url
            return str(output[0]) if output else ""
        # Plain string URL
        return str(output)
