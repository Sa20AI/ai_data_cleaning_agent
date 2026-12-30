"""Choose which AI service to use, and explain in plain words when it fails.

Groq is the default because it has a free plan. Set AI_PROVIDER=openai to switch.
Each service has its own key, so a key is never sent to the wrong company.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    name: str
    key_setting: str
    model_setting: str
    default_model: str
    base_url: str | None = None
    # Groq limits tokens per minute, so requests and answers must stay small.
    max_columns: int = 60
    max_characters: int = 60_000
    max_answer_tokens: int | None = None

    @property
    def key(self) -> str:
        return (os.getenv(self.key_setting) or "").strip()

    @property
    def model(self) -> str:
        return (os.getenv(self.model_setting) or "").strip() or self.default_model


PROVIDERS = {
    "groq": Provider(
        "Groq", "GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-120b",
        "https://api.groq.com/openai/v1",
        max_columns=40, max_characters=9_000, max_answer_tokens=3_500,
    ),
    "openai": Provider("OpenAI", "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4.1-mini"),
}
DEFAULT = "groq"


def current_provider() -> Provider:
    chosen = (os.getenv("AI_PROVIDER") or "").strip().lower()
    return PROVIDERS.get(chosen, PROVIDERS[DEFAULT])


def setup_problem() -> str:
    """Say what is missing before the AI can be used, or return an empty string."""
    chosen = (os.getenv("AI_PROVIDER") or "").strip().lower()
    if chosen and chosen not in PROVIDERS:
        return f"AI_PROVIDER is set to '{chosen}'. Use {' or '.join(PROVIDERS)}."
    provider = current_provider()
    if not provider.key:
        return f"No {provider.name} API key is set. Add {provider.key_setting} to the .env file."
    return ""


def ask(prompt: str, answer_format, timeout: int = 60):
    """Send a prompt and return the answer as an instance of answer_format."""
    from langchain_openai import ChatOpenAI

    provider = current_provider()
    options = {}
    if provider.base_url:
        options.update(base_url=provider.base_url, use_responses_api=False)
    if provider.max_answer_tokens:
        options["max_completion_tokens"] = provider.max_answer_tokens
    if provider.name == "Groq" and provider.model.startswith("openai/gpt-oss"):
        options["reasoning_effort"] = "low"

    model = ChatOpenAI(
        model=provider.model, api_key=provider.key, temperature=0,
        timeout=timeout, max_retries=1, **options,
    )
    answer = model.with_structured_output(answer_format, method="json_schema").invoke(prompt)
    if answer is None:
        raise ValueError("The AI returned no answer.")
    return answer


def explain_error(error: Exception) -> str:
    provider = current_provider()
    who, kind, text = provider.name, type(error).__name__.lower(), str(error).lower()
    status = getattr(error, "status_code", None)

    if status == 413 or "request too large" in text:
        return f"The table description was too large for {who}'s limit."
    if status == 429 or "ratelimit" in kind or "quota" in text or "429" in text:
        if who == "Groq":
            wait = "tomorrow" if "per day" in text else "in a minute"
            return f"Groq's usage limit was reached. Try again {wait}."
        return f"{who} refused the request: the account is out of credit or over its limit."
    if status == 401 or "authentication" in kind or "401" in text:
        return f"{who} rejected the API key. Check {provider.key_setting} in the .env file."
    if status == 404 or "model_not_found" in text:
        return f"{who} does not offer the model '{provider.model}' to this account."
    if status == 403:
        return f"{who} did not allow this request for the account."
    if "timeout" in kind or "connection" in kind:
        return f"{who} could not be reached."
    if "length" in kind:
        return f"{who}'s answer was cut off because it was too long."
    return f"The {who} request failed ({type(error).__name__})."
