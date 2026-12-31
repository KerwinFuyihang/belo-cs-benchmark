"""
Shared DeepSeek API client for BELO pipeline wrappers.

DeepSeek v4 API (OpenAI-compatible):
  client = OpenAI(api_key=..., base_url="https://api.deepseek.com")
  client.chat.completions.create(
      model="deepseek-v4-flash",
      messages=[...],
      stream=False,
      reasoning_effort="high",
      extra_body={"thinking": {"type": "enabled"}},
  )

Environment variables:
  DEEPSEEK_API_KEY            required
  DEEPSEEK_BASE_URL           default: https://api.deepseek.com
  DEEPSEEK_MODEL              default: deepseek-v4-flash
  DEEPSEEK_REASONING_EFFORT   default: high (set empty to omit)
  DEEPSEEK_THINKING           default: enabled for deepseek-v4-* models
  DEEPSEEK_SKIP_IMAGES        set to 1 to omit images from requests
"""

from __future__ import annotations

import base64
import mimetypes
import os
from typing import Any, Dict, List, Optional

from openai import BadRequestError, OpenAI

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"
DEFAULT_REASONING_EFFORT = "high"


def image_to_data_url(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    mime = mime or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def _resolve_api_key() -> str:
    api_key = (
        os.getenv("DEEPSEEK_API_KEY", "").strip()
        or os.getenv("API_KEY", "").strip()
    )
    if not api_key:
        raise ValueError("Missing DeepSeek credentials. Set DEEPSEEK_API_KEY.")
    return api_key


def _resolve_base_url() -> str:
    return os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip()


def _skip_images() -> bool:
    return os.getenv("DEEPSEEK_SKIP_IMAGES", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _is_v4_model(model_name: str) -> bool:
    low = model_name.lower()
    return "deepseek-v4" in low or low.startswith("v4-")


def _resolve_reasoning_effort(model_name: str) -> Optional[str]:
    raw = os.getenv("DEEPSEEK_REASONING_EFFORT")
    if raw is not None:
        raw = raw.strip()
        return raw or None
    if _is_v4_model(model_name):
        return DEFAULT_REASONING_EFFORT
    return None


def _resolve_thinking_enabled(model_name: str) -> bool:
    raw = os.getenv("DEEPSEEK_THINKING")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on", "enabled"}
    return _is_v4_model(model_name)


def _env_truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _to_plain_dict(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(exclude_none=False)
        except TypeError:
            return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}


def _collect_reasoning_text(value: Any) -> List[str]:
    """Collect DeepSeek/OpenAI-compatible reasoning fields without assuming one schema."""
    found: List[str] = []
    if isinstance(value, str):
        return found
    if isinstance(value, list):
        for item in value:
            found.extend(_collect_reasoning_text(item))
        return found
    if not isinstance(value, dict):
        return found

    for key, item in value.items():
        key_low = str(key).lower()
        if key_low in {"reasoning_content", "reasoning", "thinking"}:
            if isinstance(item, str):
                found.append(item)
            else:
                found.extend(_collect_reasoning_text(item))
        elif key_low in {"content", "text"} and value.get("type") in {"thinking", "reasoning"}:
            if isinstance(item, str):
                found.append(item)
        else:
            found.extend(_collect_reasoning_text(item))
    return found


class DeepSeekLLMClient:
    """
    Drop-in replacement for local LLMClient used by BELO pipelines.
    Expects cfg.model_path to be a DeepSeek model name (e.g. deepseek-v4-flash).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.last_response_meta: Dict[str, Any] = {}
        self.model_name = str(getattr(cfg, "model_path", "")).strip()
        if not self.model_name:
            self.model_name = os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL).strip()
        if not self.model_name:
            raise ValueError(
                "Empty model name. Pass DeepSeek model via --target-model "
                "(e.g. deepseek-v4-flash) or set DEEPSEEK_MODEL."
            )

        self.client = OpenAI(
            api_key=_resolve_api_key(),
            base_url=_resolve_base_url(),
        )
        self._skip_images = _skip_images()
        self._reasoning_effort = _resolve_reasoning_effort(self.model_name)
        self._thinking_enabled = _resolve_thinking_enabled(self.model_name)

        flags = []
        if self._skip_images:
            flags.append("images omitted")
        if self._reasoning_effort:
            flags.append(f"reasoning_effort={self._reasoning_effort}")
        if self._thinking_enabled:
            flags.append("thinking=enabled")
        suffix = f" ({', '.join(flags)})" if flags else ""
        print(f"[MODEL] DeepSeek backend: {self.model_name}{suffix}")

    def _convert_messages(
        self, messages: List[Dict[str, Any]], *, force_skip_images: bool = False
    ) -> List[Dict[str, Any]]:
        converted: List[Dict[str, Any]] = []
        skip_images = self._skip_images or force_skip_images
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
                continue

            if isinstance(content, list):
                chunks: List[Dict[str, Any]] = []
                for part in content:
                    ptype = part.get("type")
                    if ptype == "text":
                        chunks.append({"type": "text", "text": part.get("text", "")})
                    elif ptype == "image" and not skip_images:
                        img_path = part.get("image", "")
                        if img_path and os.path.exists(img_path):
                            chunks.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": image_to_data_url(img_path)},
                                }
                            )
                if chunks:
                    converted.append({"role": role, "content": chunks})
                else:
                    converted.append({"role": role, "content": ""})
                continue

            converted.append({"role": role, "content": str(content)})
        return converted

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        max_tok = getattr(self.cfg, "max_tokens", 1200) if max_tokens is None else max_tokens
        converted = self._convert_messages(messages)

        req: Dict[str, Any] = {
            "model": self.model_name,
            "messages": converted,
            "stream": False,
            "max_tokens": max_tok,
        }

        if self._reasoning_effort:
            req["reasoning_effort"] = self._reasoning_effort

        if self._thinking_enabled:
            req["extra_body"] = {"thinking": {"type": "enabled"}}

        # v4 thinking models typically ignore temperature; only pass when requested.
        if os.getenv("DEEPSEEK_PASS_TEMPERATURE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            temp = (
                getattr(self.cfg, "temperature", 0.2)
                if temperature is None
                else temperature
            )
            if temp is not None:
                req["temperature"] = temp

        image_fallback_used = False
        try:
            resp = self.client.chat.completions.create(**req)
        except BadRequestError as exc:
            err_text = str(exc)
            # Some DeepSeek endpoints currently accept only text chunks.
            if "unknown variant `image_url`" not in err_text:
                raise
            req["messages"] = self._convert_messages(messages, force_skip_images=True)
            image_fallback_used = True
            resp = self.client.chat.completions.create(**req)
        choices = getattr(resp, "choices", []) or []
        choice0 = choices[0] if choices else None
        message = getattr(choice0, "message", None)
        content = getattr(message, "content", None)
        message_dict = _to_plain_dict(message)
        choice_dict = _to_plain_dict(choice0)
        reasoning_parts = _collect_reasoning_text(message_dict) + _collect_reasoning_text(choice_dict)
        reasoning_text = "\n".join([part for part in reasoning_parts if part is not None]).strip()

        usage = getattr(resp, "usage", None)
        usage_meta: Dict[str, Any] = {}
        if usage is not None:
            usage_meta = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }

        finish_reason = getattr(choice0, "finish_reason", None) if choice0 is not None else None
        content_text = content.strip() if isinstance(content, str) else str(content or "").strip()
        empty_reason = None
        if not content_text and reasoning_text:
            empty_reason = "empty_visible_content_with_reasoning_content"
            if finish_reason == "length":
                empty_reason = "token_limit_exhausted_in_reasoning_content"
        elif not content_text:
            empty_reason = "empty_visible_content_no_reasoning_content"

        self.last_response_meta = {
            "backend": "deepseek_openai_compatible",
            "model": self.model_name,
            "finish_reason": finish_reason,
            "choice_count": len(choices),
            "content_type": type(content).__name__ if content is not None else "NoneType",
            "output_char_count": len(content_text),
            "empty_visible_content_reason": empty_reason,
            "reasoning_content_present": bool(reasoning_text),
            "reasoning_content_char_count": len(reasoning_text),
            "reasoning_effort": self._reasoning_effort,
            "thinking_enabled": self._thinking_enabled,
            "images_skipped": self._skip_images,
            "image_payload_fallback_used": image_fallback_used,
            "usage": usage_meta,
        }

        if isinstance(content, str) and content.strip():
            return content.strip()
        if reasoning_text and _env_truthy("DEEPSEEK_USE_REASONING_AS_ANSWER"):
            self.last_response_meta["used_reasoning_content_as_answer"] = True
            return reasoning_text
        return content_text
