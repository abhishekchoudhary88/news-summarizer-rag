"""
Answer Generator (Fast Gemini Streaming + Grounded RAG + Instant Fallback)
------------------------------------------------------------------------
Uses direct `models.generate_content_stream` with low-latency config
(`thinking_budget=0`, 15s HTTP timeout, and automatic model fallback)
for sub-second first-token streaming.
"""

from datetime import datetime
import re
from google import genai
from google.genai import types

MODEL_CANDIDATES = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-3-flash-preview",
    "gemini-3.6-flash",
)
DEFAULT_MODEL = MODEL_CANDIDATES[0]
MAX_HISTORY_TURNS = 3
RELEVANCE_THRESHOLD = 22.0
API_TIMEOUT_MS = 15_000

_FOLLOWUP_PATTERNS = re.compile(
    r"\b(more|that|this|it|they|them|he|she|why|how|explain|elaborate|"
    r"aur|batao|uska|uske|iski|iske|kya hua|matlab)\b",
    re.IGNORECASE,
)


def build_retrieval_query(query: str, chat_history: list[dict] | None = None) -> str:
    """
    Expand short or pronoun-heavy follow-up queries using the previous user turn
    so vector + keyword search keeps the active topic in focus.
    """
    clean_query = (query or "").strip()
    if not clean_query or not chat_history:
        return clean_query

    words = clean_query.split()
    looks_like_followup = len(words) <= 5 or bool(_FOLLOWUP_PATTERNS.search(clean_query))
    if not looks_like_followup:
        return clean_query

    last_user_msgs = [
        m.get("content", "").strip()
        for m in chat_history
        if m.get("role") == "user" and m.get("content", "").strip()
    ]
    if not last_user_msgs:
        return clean_query

    prev_topic = last_user_msgs[-1][:160]
    if prev_topic.lower() == clean_query.lower():
        return clean_query
    return f"{prev_topic} — {clean_query}"


def format_chat_history(chat_history: list[dict] | None) -> str:
    """Format the most recent conversation turns into a compact prompt block."""
    if not chat_history:
        return "No previous conversation."

    recent = chat_history[-(MAX_HISTORY_TURNS * 2) :]
    lines = []
    for msg in recent:
        speaker = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{speaker}: {content[:500]}")
    return "\n".join(lines) if lines else "No previous conversation."


def build_answer_prompt(
    query: str,
    retrieved_chunks: list[dict],
    chat_history: list[dict] | None = None,
) -> str:
    """Construct the grounded RAG prompt for Gemini."""
    useful_chunks = [c for c in (retrieved_chunks or []) if c.get("score", 0) >= RELEVANCE_THRESHOLD]
    chunks_to_show = useful_chunks if useful_chunks else (retrieved_chunks or [])

    if chunks_to_show:
        context_parts = []
        for i, chunk in enumerate(chunks_to_show, 1):
            meta = chunk.get("metadata", {})
            pub = f" | {meta['published']}" if meta.get("published") else ""
            context_parts.append(
                f"[{i}] {meta.get('source', 'Unknown')} ({meta.get('category', 'News')}{pub})\n"
                f"{chunk.get('text', '')}"
            )
        context = "\n\n".join(context_parts)
    else:
        context = "No matching live news articles found."

    history_text = format_chat_history(chat_history)
    today_str = datetime.now().strftime("%A, %d %B %Y")
    has_strong_news = bool(useful_chunks)

    return f"""Today's date: {today_str}

You are BharatPulse AI, a fast, sharp Live News Intelligence Assistant covering All-India, Rajasthan, and Global news.

PREVIOUS CONVERSATION:
{history_text}

RETRIEVED LIVE NEWS (strong_match={has_strong_news}):
{context}

USER QUESTION: {query}

INSTRUCTIONS:
1. Reply in the SAME language/style as the user (English, Hindi, or Hinglish).
2. Be crisp, direct, and easy to scan using short bullet points with bold lead-ins.
3. If the user asks about Rajasthan or specific Rajasthan cities/districts, organize updates clearly by city/topic using ONLY facts from the articles above.
4. If the retrieved news answers the question:
   - Start with `📰 **From Live News**`
   - Cite article numbers inline like `[1]`, `[2]`. Do not invent facts outside the articles.
5. If the retrieved news does NOT cover the question:
   - Start with `💡 **General Knowledge** *(not found in fetched live news)*`
   - Give a concise, helpful answer.

Answer:"""


def build_briefing_prompt(articles: list[dict]) -> str:
    """Construct an executive briefing prompt prioritizing Rajasthan + top stories."""
    sample = []
    seen_sources = {}
    for art in articles:
        src = art.get("source", "Unknown")
        if seen_sources.get(src, 0) < 2:
            sample.append(art)
            seen_sources[src] = seen_sources.get(src, 0) + 1
        if len(sample) >= 22:
            break

    lines = []
    for i, art in enumerate(sample, 1):
        pub = f" ({art['published']})" if art.get("published") else ""
        summary = f" — {art['summary'][:160]}" if art.get("summary") else ""
        lines.append(f"[{i}] [{art.get('category', 'News')} | {art.get('source', 'Source')}{pub}] {art['title']}{summary}")

    today_str = datetime.now().strftime("%A, %d %B %Y")
    return f"""Today's date: {today_str}

Live headlines:
{chr(10).join(lines)}

Create a crisp, well-structured **Today's News Briefing**:
- Start with **🇮🇳 India Top Highlights** (most important national & state news).
- Then **🏜️ Rajasthan Highlights** (key districts & state updates).
- Then **💼 Business, Tech, Sports & World**.
- Use concise bullets with bold lead-ins and cite `[1]`, `[2]`.
- Stick strictly to the headlines above.

Briefing:"""


def _format_local_fallback(error_msg: str, retrieved_chunks: list[dict] | None = None) -> str:
    """Provide a helpful error note plus instant matching live headlines if Gemini fails."""
    lines = [error_msg]
    if retrieved_chunks:
        lines.append("\n**📰 Top matching live news found locally:**")
        for i, chunk in enumerate(retrieved_chunks[:5], 1):
            meta = chunk.get("metadata", {})
            title = meta.get("title") or chunk.get("text", "")[:140]
            src = meta.get("source", "News")
            pub = f" ({meta['published']})" if meta.get("published") else ""
            lines.append(f"- **[{i}] {src}{pub}:** {title}")
    return "\n".join(lines)


def _classify_api_error(exc: Exception) -> tuple[str, bool]:
    """Return (friendly_message, is_model_not_found)."""
    err_text = str(exc)
    lower = err_text.lower()
    if "not found" in lower or "404" in lower or "is not supported" in lower:
        return err_text, True
    if "api_key" in lower or "api key" in lower or "401" in lower or "403" in lower or "permission" in lower or "unauthenticated" in lower:
        return "⚠️ **Invalid or unauthorized Gemini API key.** Please check your key in **Settings & API Key**.", False
    if "429" in lower or "quota" in lower or "rate" in lower or "resource_exhausted" in lower:
        return "⚠️ **Gemini rate limit or quota exceeded.** Please wait a moment and try again.", False
    if "timeout" in lower or "timed out" in lower:
        return "⚠️ **Gemini request timed out.** Showing matching live headlines instead.", False
    return f"⚠️ **Gemini API error:** {err_text}", False


def _make_config(model: str) -> types.GenerateContentConfig | None:
    """Disable thinking budget on Flash models for sub-second streaming latency."""
    if "2.5" in model or "3" in model:
        try:
            return types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                temperature=0.3,
            )
        except Exception:
            return types.GenerateContentConfig(temperature=0.3)
    return types.GenerateContentConfig(temperature=0.3)


def stream_gemini(
    prompt: str,
    api_key: str,
    retrieved_chunks: list[dict] | None = None,
    model: str | None = None,
):
    """
    Yield text chunks live from Gemini using `models.generate_content_stream`.
    Automatically falls back across fast Flash models and falls back to
    `interactions.create` if needed.
    """
    if not api_key or not api_key.strip():
        yield _format_local_fallback(
            "⚠️ **Gemini API key missing.** Add your key in the sidebar (or `.env`) for AI summaries.",
            retrieved_chunks,
        )
        return

    client = genai.Client(
        api_key=api_key.strip(),
        http_options=types.HttpOptions(timeout=API_TIMEOUT_MS),
    )

    candidates = (model,) + tuple(m for m in MODEL_CANDIDATES if m != model) if model else MODEL_CANDIDATES
    last_error = "⚠️ Gemini did not return any text."

    for candidate in candidates:
        emitted = False
        try:
            config = _make_config(candidate)
            for chunk in client.models.generate_content_stream(
                model=candidate,
                contents=prompt,
                config=config,
            ):
                text = getattr(chunk, "text", None)
                if text:
                    emitted = True
                    yield text
            if emitted:
                return
        except Exception as exc:
            if emitted:
                return
            friendly, is_model_err = _classify_api_error(exc)
            last_error = friendly
            if is_model_err:
                continue
            yield _format_local_fallback(friendly, retrieved_chunks)
            return

    # Final fallback to interactions API if direct generate_content models all 404'd
    try:
        interaction = client.interactions.create(model="gemini-3.6-flash", input=prompt)
        out_text = getattr(interaction, "output_text", None)
        if out_text and str(out_text).strip():
            yield str(out_text).strip()
            return
    except Exception as exc:
        last_error, _ = _classify_api_error(exc)

    yield _format_local_fallback(last_error, retrieved_chunks)


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    api_key: str,
    chat_history: list[dict] | None = None,
    model: str | None = None,
) -> str:
    """Non-streaming convenience wrapper returning the complete answer string."""
    prompt = build_answer_prompt(query, retrieved_chunks, chat_history)
    return "".join(stream_gemini(prompt, api_key, retrieved_chunks=retrieved_chunks, model=model))


def generate_daily_briefing(
    articles: list[dict],
    api_key: str,
    model: str | None = None,
) -> str:
    """Non-streaming convenience wrapper returning today's executive briefing."""
    if not articles:
        return "⚠️ No articles loaded yet. Click **Refresh live news** first."
    prompt = build_briefing_prompt(articles)
    return "".join(stream_gemini(prompt, api_key, model=model))
