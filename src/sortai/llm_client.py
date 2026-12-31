"""LM Studio client — model lifecycle management and chat completions."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from openai import OpenAI

if TYPE_CHECKING:
    from sortai.config import Config


@dataclass(slots=True)
class LLMResponse:
    content: str
    reasoning: str


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: Optional[dict]  # None if the model did not write a valid JSON object


@dataclass(slots=True)
class ChatTurn:
    content: str
    tool_calls: list[ToolCall]
    prompt_tokens: Optional[int] = None


def _parse_arguments(raw: str) -> Optional[dict]:
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


class LMStudioClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        prompts_dir: Path = Path("prompts"),
        temperature: float = 0.2,
        max_tokens: int = 2048,
        context_length: Optional[int] = None,
        ttl: Optional[int] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.prompts_dir = Path(prompts_dir)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context_length = context_length
        self.ttl = ttl
        self._openai = OpenAI(
            base_url=f"{self.base_url}/v1",
            api_key="lm-studio",
        )

    @classmethod
    def from_config(cls, cfg: "Config") -> "LMStudioClient":
        """Build a client from a Config object (single place that maps config → client params)."""
        return cls(
            base_url=cfg.lm_studio.base_url,
            model_name=cfg.lm_studio.model,
            prompts_dir=cfg.prompts_dir,
            temperature=cfg.lm_studio.temperature,
            max_tokens=cfg.lm_studio.max_tokens,
            context_length=cfg.lm_studio.context_length,
            ttl=cfg.lm_studio.model_ttl,
        )

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def is_model_loaded(self) -> bool:
        """Return True if the model has at least one loaded instance in LM Studio."""
        data = self._get_v1("models")
        for model in data.get("models", []):
            if model.get("key") == self.model_name and model.get("loaded_instances"):
                return True
        return False

    def loaded_context_length(self) -> Optional[int]:
        """Context length the model is loaded with, or None if LM Studio does not say."""
        try:
            data = self._get_v1("models")
        except RuntimeError:
            return None
        for model in data.get("models", []):
            if model.get("key") == self.model_name:
                lengths = [
                    i.get("config", {}).get("context_length") for i in model.get("loaded_instances") or []
                ]
                return min((n for n in lengths if n), default=None)
        return None

    def load_model(self) -> None:
        """POST /api/v1/models/load — no-op if TTL is set (use JIT) or model is already loaded.

        LM Studio disables TTL-based auto-eviction for explicitly pre-loaded models,
        so when TTL is configured we skip the explicit load and let the first completion
        request trigger JIT loading instead.
        """
        if self.ttl is not None:
            return
        if not self.is_model_loaded():
            payload: dict = {"model": self.model_name}
            if self.context_length is not None:
                payload["context_length"] = self.context_length
            self._post_v1("models/load", payload, timeout=300)

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------

    def complete_structured(
        self,
        prompt: str,
        json_schema: dict,
        system: Optional[str] = None,
        images: list[str] | None = None,
    ) -> LLMResponse:
        """Chat completion with a JSON schema enforced via structured output."""
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        if images:
            content: list[dict] = [{"type": "text", "text": prompt}]
            for img_b64 in images:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})

        extra: dict = {}
        if self.ttl is not None:
            extra["ttl"] = self.ttl
        response = self._openai.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_response",
                    "strict": True,
                    "schema": json_schema,
                },
            },
            **({"extra_body": extra} if extra else {}),
        )
        content = response.choices[0].message.content or ""
        return LLMResponse(content=content, reasoning="")

    def chat(
        self,
        messages: list[dict],
        tools: list[dict],
        max_tokens: Optional[int] = None,
        force_tool: bool = False,
    ) -> ChatTurn:
        """One turn of a conversation with *tools*. *force_tool* rules out a plain text answer."""
        response = self._openai.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            tool_choice="required" if force_tool else "auto",
            temperature=self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            **({"extra_body": {"ttl": self.ttl}} if self.ttl is not None else {}),
        )
        message = response.choices[0].message
        return ChatTurn(
            content=message.content or "",
            tool_calls=[
                ToolCall(id=c.id, name=c.function.name, arguments=_parse_arguments(c.function.arguments))
                for c in message.tool_calls or []
            ],
            prompt_tokens=response.usage.prompt_tokens if response.usage else None,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _post(self, api_path: str, payload: dict, timeout: int = 60) -> dict:
        """POST JSON payload to an arbitrary LM Studio API path."""
        url = f"{self.base_url}/{api_path}"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise RuntimeError(
                f"LM Studio API error {exc.code} on POST /{api_path}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach LM Studio at {self.base_url}.\n"
                "Make sure the local server is running:\n"
                "  1. Open LM Studio and click the Developer tab in the left sidebar.\n"
                "  2. Click the toggle next to 'Status: Stopped' to start the server."
            ) from exc

    def _get_v1(self, endpoint: str, timeout: int = 30) -> dict:
        url = f"{self.base_url}/api/v1/{endpoint}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            raise RuntimeError(
                f"LM Studio API error {exc.code} on GET /api/v1/{endpoint}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach LM Studio at {self.base_url}.\n"
                "Make sure the local server is running:\n"
                "  1. Open LM Studio and click the Developer tab in the left sidebar.\n"
                "  2. Click the toggle next to 'Status: Stopped' to start the server."
            ) from exc

    def _post_v1(self, endpoint: str, payload: dict, timeout: int = 60) -> dict:
        return self._post(f"api/v1/{endpoint}", payload, timeout)
