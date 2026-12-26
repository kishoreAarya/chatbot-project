import os
import urllib.request
import json
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError
from langchain_openai import ChatOpenAI

load_dotenv()

TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, InternalServerError)


def _fetch_chat_model(base_url: str, api_key: str, preferred_keywords: list[str], require_instruct: bool = False) -> str | None:
    """Queries /models and strictly picks a verified chat-completion model (never returns embedding/vision models)."""
    try:
        req = urllib.request.Request(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            models = [m["id"] for m in data.get("data", [])]

            blocked = (
                "guard", "whisper", "embed", "starcoder", "code", "r1",
                "thinking", "mistral-large-4", "gpt-oss", "vision", "vl",
                "reward", "parse", "deplot", "kosmos", "neva", "vila", "audio", "tts"
            )
            valid_models = [
                m for m in models
                if not any(b in m.lower() for b in blocked)
                and (not require_instruct or "instruct" in m.lower())
            ]

            for kw in preferred_keywords:
                for m in valid_models:
                    if kw in m.lower():
                        return m
            return valid_models[0] if valid_models else None
    except Exception as e:
        print(f"[LLM Router Warning] Could not fetch models from {base_url}: {e}")
        return None


def _wrap_with_retries(llm):
    return llm.with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS,
        stop_after_attempt=3,
        wait_exponential_jitter=True,
    )


def _build_providers(temperature: float, schema=None):
    providers = []

    # 1. GROQ (Fastest chat & JSON-mode support)
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        groq_model = _fetch_chat_model(
            "https://api.groq.com/openai/v1",
            groq_key,
            ["qwen", "llama-3.3", "llama-3.1", "gemma"],
            require_instruct=False,
        )
        if groq_model:
            print(f"[LLM Router] Registered Groq: {groq_model}")
            groq = ChatOpenAI(
                model=groq_model,
                base_url="https://api.groq.com/openai/v1",
                api_key=groq_key,
                temperature=temperature,
            )
            if schema:
                groq = groq.with_structured_output(schema, method="json_mode")
            providers.append(_wrap_with_retries(groq))

    # 2. NVIDIA NIM (Strictly require '-instruct' so non-chat NIM endpoints never get picked)
    nvidia_key = os.environ.get("NVIDIA_API_KEY")
    if nvidia_key:
        nvidia_model = _fetch_chat_model(
            "https://integrate.api.nvidia.com/v1",
            nvidia_key,
            ["meta/llama-3.3-70b-instruct", "meta/llama-3.1-70b-instruct", "meta/llama-3.1-8b-instruct", "instruct"],
            require_instruct=True,
        )
        if nvidia_model:
            print(f"[LLM Router] Registered NVIDIA NIM: {nvidia_model}")
            nvidia = ChatOpenAI(
                model=nvidia_model,
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=nvidia_key,
                temperature=temperature,
                max_tokens=1500,
            )
            if schema:
                nvidia = nvidia.with_structured_output(schema, method="json_mode")
            providers.append(_wrap_with_retries(nvidia))

    # 3. OPENROUTER (Auto-resets daily quota)
    or_key = os.environ.get("OPENROUTER_API_KEY")
    if or_key:
        print("[LLM Router] Registered OpenRouter: openrouter/free")
        openrouter = ChatOpenAI(
            model="openrouter/free",
            base_url="https://openrouter.ai/api/v1",
            api_key=or_key,
            temperature=temperature,
            max_tokens=1500,
            extra_body={"reasoning": {"effort": "none"}},
        )
        if schema:
            openrouter = openrouter.with_structured_output(schema, method="json_mode")
        providers.append(_wrap_with_retries(openrouter))

    if not providers:
        raise ValueError("No valid chat models or API keys found! Check GROQ_API_KEY, NVIDIA_API_KEY, OPENROUTER_API_KEY.")

    return providers[0].with_fallbacks(providers[1:]) if len(providers) > 1 else providers[0]


def get_resilient_llm(temperature: float = 0.0):
    return _build_providers(temperature=temperature, schema=None)


def get_structured_llm(schema, temperature: float = 0.0):
    return _build_providers(temperature=temperature, schema=schema)