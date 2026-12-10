"""Qwen 호출(OpenAI 호환). 호출마다 모델·시간·토큰 기록을 돌려준다."""
import json
import re
import time
from functools import lru_cache

from openai import OpenAI

from app import config


@lru_cache(maxsize=1)
def client() -> OpenAI:
    return OpenAI(api_key=config.QWEN_API_KEY, base_url=config.QWEN_BASE_URL or None, timeout=120, max_retries=2)


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def chat_json(system: str, user: str, model: str, purpose: str, thinking: bool = False) -> tuple[dict, dict]:
    """JSON 응답을 받는다. system 프롬프트에 'JSON' 단어가 있어야 한다."""
    t0 = time.perf_counter()
    resp = client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=0,
        extra_body={"enable_thinking": thinking},
    )
    ms = round((time.perf_counter() - t0) * 1000, 1)
    usage = resp.usage
    record = {
        "model": model,
        "purpose": purpose,
        "thinking": thinking,
        "ms": ms,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }
    return _parse_json(resp.choices[0].message.content), record
