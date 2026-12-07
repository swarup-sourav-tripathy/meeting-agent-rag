import os

from langchain_google_genai import ChatGoogleGenerativeAI


def get_gemini_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set GOOGLE_API_KEY in the project's .env file to use Gemini.")
    return api_key


def get_llm(temperature: float = 0.3) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite",
        api_key=get_gemini_api_key(),
        vertexai=False,
        temperature=temperature,
    )
