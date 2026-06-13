"""Optional Gemini-powered answer synthesis for the RAG pipeline.

Wraps Google's Generative Language REST API directly with `requests` (no extra
SDK to install). Built for a FREE-tier key:

  * "thinking" is disabled (thinking_budget=0) so output tokens aren't burned on
    hidden reasoning — on gemini-2.5-flash this makes answers cheaper and faster;
  * the response length is capped (max_output_tokens);
  * a persistent on-disk counter enforces a HARD daily call limit, so you can
    never blow past your quota by accident. The cap resets at local midnight.

The API key is read from the GEMINI_API_KEY environment variable, which
src.config loads from the gitignored .env file. Nothing is ever hard-coded.

Settings live under `gemini:` in config/config.yaml.
"""

import json
import os
from datetime import date

import requests

from src.config import PROJECT_ROOT

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Daily-usage counter (gitignored). One small JSON: {"date": "...", "count": N}.
USAGE_FILE = PROJECT_ROOT / ".gemini_usage.json"


class GeminiError(RuntimeError):
    """Configuration, network, or API error from the Gemini integration."""


class DailyLimitReached(GeminiError):
    """The local hard daily call cap was hit (protects free-tier quota)."""


def _read_usage() -> dict:
    """Return today's usage record, resetting automatically on a new date."""
    today = date.today().isoformat()
    if USAGE_FILE.exists():
        try:
            data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
            if data.get("date") == today:
                return {"date": today, "count": int(data.get("count", 0))}
        except (ValueError, OSError):
            pass
    return {"date": today, "count": 0}


def usage_today() -> int:
    """How many Gemini calls have been made so far today."""
    return _read_usage()["count"]


def remaining_today(cfg) -> int:
    """Calls left before the configured daily cap is reached."""
    return max(0, int(cfg.gemini.daily_limit) - usage_today())


def _bump_usage() -> None:
    data = _read_usage()
    data["count"] += 1
    USAGE_FILE.write_text(json.dumps(data), encoding="utf-8")


def generate(prompt: str, cfg) -> str:
    """Send one prompt to Gemini and return the answer text.

    Enforces the hard daily cap *before* calling out, and only counts a call
    once it returns successfully (so network/quota failures don't eat your
    local budget). Raises GeminiError / DailyLimitReached on any problem.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise GeminiError(
            "GEMINI_API_KEY is not set. Add it to the .env file in the project root "
            "(see .env), then retry."
        )

    limit = int(cfg.gemini.daily_limit)
    if usage_today() >= limit:
        raise DailyLimitReached(
            f"Daily Gemini limit reached ({limit} calls). This local guard protects "
            "your free-tier quota and resets at midnight (local time). Raise "
            "`gemini.daily_limit` in config/config.yaml to allow more."
        )

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "maxOutputTokens": int(cfg.gemini.max_output_tokens),
            "temperature": float(cfg.gemini.temperature),
            # thinking_budget=0 turns off hidden reasoning tokens on 2.5-flash.
            "thinkingConfig": {"thinkingBudget": int(cfg.gemini.thinking_budget)},
        },
    }

    try:
        resp = requests.post(
            API_URL.format(model=cfg.gemini.model),
            params={"key": api_key},
            json=payload,
            timeout=30,
        )
    except requests.RequestException as exc:
        raise GeminiError(f"Network error calling Gemini: {exc}") from exc

    if resp.status_code == 429:
        raise GeminiError(
            "Gemini quota / rate limit exceeded on Google's side (HTTP 429). "
            "Wait a bit and try again."
        )
    if resp.status_code != 200:
        raise GeminiError(f"Gemini API error {resp.status_code}: {resp.text[:300]}")

    # Successful call — record it against today's budget.
    _bump_usage()

    data = resp.json()
    try:
        parts = data["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError):
        text = ""

    if not text:
        finish = (data.get("candidates") or [{}])[0].get("finishReason", "?")
        raise GeminiError(
            f"Gemini returned no text (finishReason={finish}). Try increasing "
            "`gemini.max_output_tokens` in config/config.yaml."
        )
    return text
