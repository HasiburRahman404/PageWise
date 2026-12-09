"""One small wrapper around the chat LLM. Switch provider with LLM_PROVIDER=groq|gemini in .env.

chat_json(system, user) -> (dict, usage). The model must answer with ONE JSON object.
Temperature 0, a timeout, one retry for normal errors, and waiting on rate limits (429).
Any failure raises LLMError.
"""

import json
import logging
import re
import time

from app import config

log = logging.getLogger("pagewise.llm")
RETRY_WAIT_SECONDS = 2          # wait before the one retry after a normal error
MAX_RATE_LIMIT_TRIES = 4        # free tiers have a tokens-per-minute limit (HTTP 429)
MAX_RATE_LIMIT_WAIT = 30.0      # never wait longer than this for one 429


class LLMError(Exception):
    """The language model is not available or did not return valid JSON."""


def parse_json(text: str) -> dict:
    """Read the model's JSON. If there is extra text around it, take the {...} part."""
    text = (text or "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise LLMError("The model did not return JSON.")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as error:
            raise LLMError(f"The model returned broken JSON: {error}")
    if not isinstance(data, dict):
        raise LLMError("The model returned JSON, but not an object.")
    return data


def _call_groq(system: str, user: str) -> tuple[str, dict]:
    """One Groq chat call in JSON mode. Returns (text, usage)."""
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
    extra = {}
    if config.GROQ_MODEL.startswith("openai/gpt-oss"):
        # Reasoning model: think internally, but only return the final JSON.
        extra = {"reasoning_effort": config.LLM_REASONING_EFFORT, "include_reasoning": False}
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=config.LLM_TEMPERATURE,
        **extra,
    )
    usage = response.usage
    return response.choices[0].message.content or "", {
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
    }


def _call_gemini(system: str, user: str) -> tuple[str, dict]:
    """One Gemini call that must return JSON. Returns (text, usage)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY,
                          http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT_SECONDS * 1000))
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=user,
        config=types.GenerateContentConfig(system_instruction=system,
                                           temperature=config.LLM_TEMPERATURE,
                                           response_mime_type="application/json"),
    )
    meta = response.usage_metadata
    return response.text or "", {
        "input_tokens": getattr(meta, "prompt_token_count", 0) or 0,
        "output_tokens": getattr(meta, "candidates_token_count", 0) or 0,
    }


def rate_limit_wait(error: Exception) -> float | None:
    """If the error is a rate limit (429), return how many seconds to wait; else None.

    Groq says e.g. "Please try again in 2.625s" or "in 1m3.5s".
    """
    text = str(error)
    if "429" not in text and "rate limit" not in text.lower() and "RESOURCE_EXHAUSTED" not in text:
        return None
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    seconds = (int(match.group(1) or 0) * 60 + float(match.group(2))) if match else 10.0
    return min(seconds + 0.5, MAX_RATE_LIMIT_WAIT)


def chat_json(system: str, user: str) -> tuple[dict, dict]:
    """Ask the configured LLM and return (parsed JSON object, token usage). Raises LLMError."""
    if not config.has_llm_key():
        raise LLMError(f"No API key for LLM_PROVIDER={config.LLM_PROVIDER} in .env")
    call = _call_gemini if config.LLM_PROVIDER == "gemini" else _call_groq

    last_error: Exception | None = None
    normal_errors = 0
    for attempt in range(1, MAX_RATE_LIMIT_TRIES + 1):
        try:
            text, usage = call(system, user)
            return parse_json(text), usage
        except Exception as error:  # timeout, network, rate limit, bad JSON ...
            last_error = error
            wait = rate_limit_wait(error)
            if wait is not None:                      # 429: wait as long as the provider asks
                log.warning("Rate limit (attempt %d), waiting %.1f s", attempt, wait)
                time.sleep(wait)
                continue
            normal_errors += 1
            log.warning("LLM call failed (attempt %d): %s", attempt, error)
            if normal_errors >= 2:                    # other errors: only one retry
                break
            time.sleep(RETRY_WAIT_SECONDS)
    raise LLMError(f"The language model is not available right now: {last_error}")
