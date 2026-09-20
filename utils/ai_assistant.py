"""A minimal OpenAI integration for concise dataset explanations."""

import os

from openai import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, OpenAI, OpenAIError, RateLimitError

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def api_key_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def _unavailable_message(feature: str, reason: str) -> str:
    messages = {
        "missing_key": f"Live OpenAI {feature} is unavailable until OPENAI_API_KEY is configured.",
        "invalid_key": f"Live OpenAI {feature} is temporarily unavailable because the API key could not be verified. Your dataset analysis and local insights are still available.",
        "quota": f"Live OpenAI {feature} is temporarily unavailable because the API account has no remaining credits. Your dataset analysis and local insights are still available.",
        "rate_limit": f"Live OpenAI {feature} is temporarily unavailable because the API rate limit was reached. Please try again shortly; your dataset analysis and local insights are still available.",
        "connection": f"Live OpenAI {feature} is temporarily unavailable because DataLens AI could not connect to OpenAI. Check your connection and try again; your dataset analysis and local insights are still available.",
        "api_error": f"Live OpenAI {feature} is temporarily unavailable due to an API service error. Your dataset analysis and local insights are still available.",
    }
    return messages[reason]


def _get_error_code(error: RateLimitError) -> str:
    """Read the SDK's specific billing/rate-limit code without displaying it."""
    error_code = getattr(error, "code", None)
    if not error_code:
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            error_code = body.get("code")
    return str(error_code or "").lower()


def _create_response(instructions: str, prompt: str, feature: str) -> tuple[str | None, str | None]:
    if not api_key_available():
        return None, _unavailable_message(feature, "missing_key")
    try:
        response = OpenAI().responses.create(model=MODEL, instructions=instructions, input=prompt, store=False)
        answer = response.output_text.strip()
        return (answer, None) if answer else (None, "The AI returned an empty response. Please try again.")
    except RateLimitError as error:
        error_code = _get_error_code(error)
        if error_code in {"insufficient_quota", "credit_balance_exhausted"}:
            return None, _unavailable_message(feature, "quota")
        return None, _unavailable_message(feature, "rate_limit")
    except AuthenticationError:
        return None, _unavailable_message(feature, "invalid_key")
    except (APIConnectionError, APITimeoutError):
        return None, _unavailable_message(feature, "connection")
    except APIStatusError:
        return None, _unavailable_message(feature, "api_error")
    except OpenAIError:
        return None, _unavailable_message(feature, "api_error")
    except Exception:
        return None, _unavailable_message(feature, "api_error")


def generate_ai_insights(dataset_context: str) -> tuple[str | None, str | None]:
    instructions = "You are DataLens AI, a kind data-analysis tutor for students. Explain only what is supported by the supplied summary. Use short Markdown bullets, plain language, and suggest 2-3 practical next steps. Do not invent rows or causal conclusions."
    return _create_response(instructions, f"Give a student-friendly insight summary for this dataset:\n\n{dataset_context}", "insights")


def ask_dataset_question(question: str, dataset_context: str) -> tuple[str | None, str | None]:
    instructions = "You are DataLens AI, a student-friendly dataset tutor. Answer using only the supplied summary. Be concise, explain uncertainty, and do not claim to inspect raw rows that are not included."
    return _create_response(instructions, f"DATASET CONTEXT:\n{dataset_context}\n\nSTUDENT QUESTION: {question}", "question answering")
