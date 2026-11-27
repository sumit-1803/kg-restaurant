"""One small wrapper so the LLM provider is a config change, not a code change.

Groq, Gemini, Ollama and OpenAI all speak the OpenAI chat API, so we use the
`openai` client with a different base URL. Set these in a `.env` file:

    LLM_BASE_URL=https://api.groq.com/openai/v1      # free tier
    LLM_API_KEY=gsk_...
    LLM_MODEL=openai/gpt-oss-120b

    # or fully local and free (install Ollama, then `ollama pull qwen2.5:7b`):
    LLM_BASE_URL=http://localhost:11434/v1
    LLM_API_KEY=ollama
    LLM_MODEL=qwen2.5:7b
"""
from __future__ import annotations

import os

from openai import OpenAI


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))


def chat(system: str, user: str, temperature: float = 0.0) -> str:
    client = OpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        api_key=os.environ.get("LLM_API_KEY", "missing-key"),
    )
    resp = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "openai/gpt-oss-120b"),
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content or ""
