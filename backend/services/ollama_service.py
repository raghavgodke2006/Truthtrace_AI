"""Ollama local LLM integration service with status checks and strict JSON validation."""

import json
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import requests

from backend.config import get_settings
from backend.utils.logging_utils import get_logger


logger = get_logger(__name__)


class OllamaService:
    """Client for local Ollama API (no external paid APIs)."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, timeout: Optional[int] = None):
        cfg = get_settings()
        self.base_url = (base_url or cfg.ollama_base_url).rstrip("/")
        self.model = model or cfg.ollama_model
        self.timeout = timeout or cfg.ollama_timeout_seconds

    def get_status(self) -> Dict[str, Any]:
        """Check Ollama service connectivity, installed models, and setup guidance."""
        ollama_cli = shutil.which("ollama")
        guidance = self._install_guidance(self.model)

        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("name") for m in payload.get("models", []) if m.get("name")]
            model_available = self._is_model_installed(self.model, models)
            return {
                "connected": True,
                "base_url": self.base_url,
                "configured_model": self.model,
                "model_available": model_available,
                "installed_models": models,
                "cli_found": bool(ollama_cli),
                "recommended_models": ["qwen2.5:7b", "llama3.1:8b", "gemma3:4b"],
                "guidance": None if model_available else guidance,
                "error": None if model_available else f"Configured model '{self.model}' is not pulled in Ollama.",
            }
        except Exception as exc:
            return {
                "connected": False,
                "base_url": self.base_url,
                "configured_model": self.model,
                "model_available": False,
                "installed_models": [],
                "cli_found": bool(ollama_cli),
                "recommended_models": ["qwen2.5:7b", "llama3.1:8b", "gemma3:4b"],
                "guidance": guidance,
                "error": f"Ollama unreachable at {self.base_url}: {exc}",
            }

    @staticmethod
    def _is_model_installed(target: str, installed: List[str]) -> bool:
        if target in installed:
            return True
        if ":" not in target and f"{target}:latest" in installed:
            return True
        return False

    @staticmethod
    def _install_guidance(model: str) -> Dict[str, Any]:
        return {
            "install_steps": [
                "Install Ollama from https://ollama.com/download (or via winget: `winget install Ollama.Ollama`).",
                "Start the Ollama service (`ollama serve` or launch the Ollama desktop app).",
                f"Download the configured local model: `ollama pull {model}` (verify disk space first).",
            ],
            "pull_command": f"ollama pull {model}",
            "service_command": "ollama serve",
        }

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.15,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        Call Ollama /api/chat requesting JSON output and parse robustly.
        Returns (parsed_json, error_message).
        """
        status = self.get_status()
        if not status["connected"]:
            return None, status["error"]
        if not status["model_available"]:
            return None, status["error"]

        body = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "format": "json",
            "options": {
                "temperature": temperature,
                "num_ctx": 4096,
                "num_predict": 1100,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=body,
                timeout=self.timeout,
            )
            if resp.status_code == 400 and "think" in resp.text.lower():
                body.pop("think", None)
                resp = requests.post(
                    f"{self.base_url}/api/chat",
                    json=body,
                    timeout=self.timeout,
                )
            if resp.status_code >= 400:
                return None, f"Ollama generation failed ({resp.status_code}): {resp.text[:300]}"
            data = resp.json()
            msg = data.get("message") or {}
            raw_content = msg.get("content") or ""
            parsed = self._extract_json_object(raw_content)
            if parsed is None:
                return None, "Ollama returned a non-JSON or malformed JSON response."
            return parsed, None
        except Exception as exc:
            logger.warning("Ollama generation failed: %s", exc)
            return None, f"Ollama generation failed: {exc}"

    @staticmethod
    def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        cleaned = text.strip()
        try:
            obj = json.loads(cleaned)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
