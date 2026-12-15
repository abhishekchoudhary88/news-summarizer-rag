"""
BharatPulse AI — All-India & Rajasthan Live News Chatbot
--------------------------------------------------------
Features:
- Pan-India (National, North, West, South, East, Business/Tech, Sports) + Rajasthan + World news
- Automatic daily "Top Highlights" importance ranking on the home screen
- Instant cached RAG store (`@st.cache_resource(ttl=300)`) + bilingual EN <-> HI search
- Real-time Gemini token streaming (`thinking_budget=0`) with full CSS animations
- Consistent Dark & Light ChatGPT-style themes across all Streamlit containers
"""

from datetime import datetime
import html
import os

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import streamlit as st

from answer_generator import (
    build_answer_prompt,
    build_briefing_prompt,
    build_retrieval_query,
    stream_gemini,
)
import auth
import chat_store
from news_fetcher import (
    FEED_CATEGORIES,
    RSS_FEEDS,
    extract_top_highlights,
    fetch_articles,
)
from rag_pipeline import EMBEDDING_MODEL_NAME, NewsRAGStore

load_dotenv()

st.set_page_config(
    page_title="BharatPulse AI — India & Rajasthan Live News",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="expanded",
)

DEFAULT_SESSION_TITLE = "New chat"
ALL_CATEGORIES = sorted(set(FEED_CATEGORIES.values()))

# ---------------- CACHING ----------------
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource(ttl=300, show_spinner=False)
def get_live_news_bundle(feed_tuple: tuple[str, ...], limit_per_feed: int = 10, refresh_nonce: int = 0):
    """Fetch pan-India + Rajasthan feeds, build FAISS index once, and share for 5 minutes."""
    _ = refresh_nonce
    model = load_embedding_model()
    articles, errors = fetch_articles(list(feed_tuple), limit_per_feed=limit_per_feed)
    store = NewsRAGStore(model=model)
    if articles:
        store.build_index(articles)
    fetched_time = datetime.now().strftime("%I:%M %p")
    return articles, store, errors, fetched_time


def get_gemini_api_key() -> tuple[str, str]:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "env"
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key:
            return secret_key, "secrets"
    except Exception:
        pass
    return "", ""


def make_session_title(first_message: str) -> str:
    title = " ".join(first_message.strip().split())
    return title[:32] + "..." if len(title) > 35 else title


def format_sources_payload(retrieved_chunks: list[dict]) -> list[dict]:
    sources = []
    seen = set()
    for chunk in retrieved_chunks or []:
        meta = chunk.get("metadata", {})
        title = meta.get("title", "").strip()
        if not title or title in seen:
            continue
        seen.add(title)
        sources.append({
            "title": title,
            "link": meta.get("link", ""),
            "source": meta.get("source", "Unknown"),
            "category": meta.get("category", "General"),
            "published": meta.get("published", ""),
            "score": chunk.get("score", 0),
        })
    return sources


def render_sources_expander(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
        for src in sources:
            source_name = html.escape(str(src.get("source", "Unknown")))
            score = html.escape(str(src.get("score", 0)))
            title = html.escape(str(src.get("title", "Untitled")))
            published = html.escape(str(src.get("published", "")))
            link = str(src.get("link", "")).strip()

            pub_html = f'<span class="pub-pill">• {published}</span>' if published else ""
            if link.startswith(("http://", "https://")):
                safe_link = html.escape(link, quote=True)
                title_html = f'<a href="{safe_link}" target="_blank" rel="noopener noreferrer" class="source-link">{title} ↗</a>'
            else:
                title_html = f'<span class="source-link">{title}</span>'

            st.markdown(
                f'<div class="source-card">'
                f'<span class="source-pill">{source_name}</span>'
                f'<span class="score-pill">{score}% match</span>'
                f'{pub_html}<br>'
                f'<div style="margin-top:5px;">{title_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def ensure_user_sessions_loaded(user_id: str) -> None:
    if st.session_state.get("loaded_user_id") == user_id and "sessions" in st.session_state:
        return
    sessions = chat_store.load_user_sessions(user_id)
    if not sessions:
        sid, sdata = chat_store.create_session(user_id, DEFAULT_SESSION_TITLE)
        sessions = {sid: sdata}
    st.session_state.sessions = sessions
    st.session_state.current_session_id = next(iter(sessions.keys()))
    st.session_state.loaded_user_id = user_id


def start_new_chat(user_id: str) -> None:
    sid, sdata = chat_store.create_session(user_id, DEFAULT_SESSION_TITLE)
    st.session_state.sessions[sid] = sdata
    st.session_state.current_session_id = sid
    st.session_state.target_view = "Chat"


def build_followup_chips(last_user_query: str) -> list[str]:
    q_lower = (last_user_query or "").lower()
    if any(k in q_lower for k in ("rajasthan", "jaipur", "jodhpur", "udaipur", "kota", "bikaner", "ajmer")):
        return [
            "Aur detail mein batao",
            "Pure India ki baaki top news?",
            "Key takeaways bullet points mein do",
        ]
    return [
        "Aur detail mein explain karo",
        "Rajasthan mein aaj kya khaas hai?",
        "Iske 3 main takeaways batao",
    ]


# ---------------- THEME & ANIMATION SYSTEM ----------------
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "dark"

is_dark = st.session_state.theme_mode == "dark"

THEME_VARS = (
    """
    --bg: #212121;
    --sidebar-bg: #171717;
    --surface: #2B2B30;
    --surface-hover: #35353C;
    --user-bubble: #2F2F2F;
    --text: #F3F4F6;
    --muted: #A1A1AA;
    --border: #3F3F46;
    --accent: #10A37F;
    --accent-soft: rgba(16, 163, 127, 0.18);
    --accent-border: rgba(16, 163, 127, 0.45);
    --highlight-bg: linear-gradient(135deg, rgba(245, 158, 11, 0.14) 0%, rgba(16, 163, 127, 0.12) 100%);
    --highlight-border: rgba(245, 158, 11, 0.42);
    --highlight-tag-bg: rgba(245, 158, 11, 0.2);
    --highlight-tag-text: #FBBF24;
    --source-pill-bg: rgba(59, 130, 246, 0.2);
    --source-pill-text: #93C5FD;
    --shadow: 0 8px 28px rgba(0, 0, 0, 0.4);
    """
    if is_dark
    else
    """
    --bg: #FFFFFF;
    --sidebar-bg: #F8FAFC;
    --surface: #FFFFFF;
    --surface-hover: #F1F5F9;
    --user-bubble: #F1F5F9;
    --text: #0F172A;
    --muted: #64748B;
    --border: #E2E8F0;
    --accent: #10A37F;
    --accent-soft: #ECFDF5;
    --accent-border: #A7F3D0;
    --highlight-bg: linear-gradient(135deg, #FFFBEB 0%, #ECFDF5 100%);
    --highlight-border: #FCD34D;
    --highlight-tag-bg: #FEF3C7;
    --highlight-tag-text: #B45309;
    --source-pill-bg: #EFF6FF;
    --source-pill-text: #1D4ED8;
    --shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
    """
)

st.markdown(
    f"""
<style>
    :root {{
        {THEME_VARS}
        color-scheme: {"dark" if is_dark else "light"};
    }}

    @keyframes fadeSlideUp {{
        from {{ opacity: 0; transform: translateY(12px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes slideInRight {{
        from {{ opacity: 0; transform: translateX(16px) scale(0.98); }}
        to   {{ opacity: 1; transform: translateX(0) scale(1); }}
    }}
    @keyframes slideInLeft {{
        from {{ opacity: 0; transform: translateX(-10px); }}
        to   {{ opacity: 1; transform: translateX(0); }}
    }}
    @keyframes floatOrb {{
        0%, 100% {{ transform: translateY(0) scale(1); box-shadow: 0 0 0 0 rgba(16, 163, 127, 0.28); }}
        50%      {{ transform: translateY(-4px) scale(1.03); box-shadow: 0 0 0 12px rgba(16, 163, 127, 0); }}
    }}
    @keyframes liveDotPulse {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50%      {{ opacity: 0.4; transform: scale(0.85); }}
    }}
    @keyframes shimmerSweep {{
        0%   {{ background-position: -400px 0; }}
        100% {{ background-position: 400px 0; }}
    }}
    @keyframes tickerScroll {{
        0%   {{ transform: translateX(0); }}
        100% {{ transform: translateX(-50%); }}
    }}

    /* ---- GLOBAL DARK/LIGHT SURFACES ---- */
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{
        background-color: var(--bg) !important;
        color: var(--text) !important;
    }}
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4,
    [data-testid="stMarkdownContainer"] strong,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {{
        color: var(--text) !important;
    }}
    [data-testid="stCaptionContainer"] {{
        opacity: 0.78;
    }}

    footer {{ visibility: hidden; }}
    .stDeployButton, [data-testid="stAppDeployButton"] {{ display: none !important; }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
        box-shadow: none !important;
    }}
    header[data-testid="stHeader"] button,
    [data-testid="collapsedControl"] button {{
        color: var(--text) !important;
    }}

    /* Centered ChatGPT Column with clear headroom */
    .block-container {{
        max-width: 820px;
        padding-top: 3.75rem !important;
        padding-bottom: 3rem;
    }}

    /* ---- TOPBAR ---- */
    .topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        padding: 0.25rem 0 0.85rem 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 0.7rem;
        animation: fadeSlideUp 0.3s ease-out;
    }}
    .topbar-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 1.06rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.015em;
    }}
    .topbar-sub {{
        font-weight: 500;
        color: var(--muted);
        font-size: 0.84rem;
    }}
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--muted);
        background: var(--surface);
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        border: 1px solid var(--border);
    }}
    .status-pill.live {{
        color: var(--accent);
        background: var(--accent-soft);
        border-color: var(--accent-border);
    }}
    .live-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--accent);
        display: inline-block;
        animation: liveDotPulse 1.6s infinite;
    }}

    /* ---- LIVE BREAKING TICKER ---- */
    .ticker-wrap {{
        width: 100%;
        overflow: hidden;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.36rem 0.8rem;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        gap: 0.65rem;
        animation: fadeSlideUp 0.4s ease-out;
    }}
    .ticker-badge {{
        background: var(--accent);
        color: #FFFFFF;
        font-size: 0.66rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        flex-shrink: 0;
        text-transform: uppercase;
    }}
    .ticker-viewport {{
        overflow: hidden;
        flex: 1;
        mask-image: linear-gradient(90deg, transparent, #000 5%, #000 95%, transparent);
    }}
    .ticker-track {{
        display: inline-flex;
        white-space: nowrap;
        gap: 2.2rem;
        animation: tickerScroll 45s linear infinite;
        font-size: 0.81rem;
        color: var(--muted);
    }}
    .ticker-wrap:hover .ticker-track {{
        animation-play-state: paused;
    }}

    /* ---- WELCOME HERO ---- */
    .welcome-wrap {{
        text-align: center;
        margin: 1.6vh auto 1.2rem auto;
        animation: fadeSlideUp 0.42s ease-out;
    }}
    .welcome-orb {{
        width: 56px;
        height: 56px;
        border-radius: 50%;
        background: radial-gradient(circle at 30% 30%, rgba(16, 163, 127, 0.28), rgba(245, 158, 11, 0.16));
        border: 1px solid var(--accent-border);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.65rem;
        margin-bottom: 0.75rem;
        animation: floatOrb 2.8s ease-in-out infinite;
    }}
    .welcome-title {{
        font-size: clamp(1.38rem, 3.6vw, 1.92rem);
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.25;
    }}
    .welcome-sub {{
        font-size: 0.9rem;
        color: var(--muted);
        margin-top: 0.4rem;
    }}
    .region-strip {{
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 0.42rem;
        margin-top: 0.75rem;
    }}
    .region-chip {{
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text);
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.22rem 0.68rem;
        transition: border-color 0.18s ease, transform 0.18s ease;
    }}
    .region-chip:hover {{
        border-color: var(--accent);
        transform: translateY(-1px);
    }}

    /* ---- DAILY HIGHLIGHTS SECTION ---- */
    .section-heading {{
        font-size: 0.84rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: 0.02em;
        margin: 1.1rem 0 0.55rem 0;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }}
    .highlight-card {{
        background: var(--highlight-bg);
        border: 1px solid var(--highlight-border);
        border-radius: 15px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.45rem;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
        animation: fadeSlideUp 0.35s ease-out;
    }}
    .highlight-card:hover {{
        transform: translateY(-2px);
        box-shadow: var(--shadow);
    }}
    .highlight-badge {{
        display: inline-block;
        background: var(--highlight-tag-bg);
        color: var(--highlight-tag-text);
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 5px;
    }}
    .highlight-title {{
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--text);
        margin-top: 0.42rem;
        line-height: 1.4;
    }}
    .highlight-meta {{
        font-size: 0.73rem;
        color: var(--muted);
        margin-top: 0.35rem;
    }}

    /* ---- BUTTONS & STARTER CARDS ---- */
    div[data-testid="stVerticalBlock"] .stButton > button {{
        border-radius: 14px;
        border: 1px solid var(--border);
        background: var(--surface);
        color: var(--text);
        font-size: 0.85rem;
        font-weight: 500;
        min-height: 42px;
        padding: 0.6rem 0.9rem;
        text-align: left;
        justify-content: flex-start;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        transition: all 0.18s cubic-bezier(0.22, 1, 0.36, 1);
        animation: fadeSlideUp 0.38s ease-out backwards;
    }}
    div[data-testid="stVerticalBlock"] .stButton > button:hover {{
        background: var(--surface-hover);
        border-color: var(--accent);
        color: var(--text);
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(16, 163, 127, 0.14);
    }}
    div[data-testid="stVerticalBlock"] .stButton > button[kind="primary"] {{
        background: var(--accent);
        border-color: var(--accent);
        color: #FFFFFF;
        justify-content: center;
        font-weight: 600;
    }}
    div[data-testid="stVerticalBlock"] .stButton > button[kind="primary"]:hover {{
        filter: brightness(1.08);
        color: #FFFFFF;
    }}

    /* ---- CHAT MESSAGES ---- */
    div[data-testid="stChatMessage"] {{
        background: transparent !important;
        border: none !important;
        padding: 0.45rem 0;
        gap: 0.85rem;
    }}
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
        flex-direction: row-reverse;
        animation: slideInRight 0.24s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] {{
        background-color: var(--user-bubble) !important;
        color: var(--text) !important;
        border: 1px solid var(--border);
        border-radius: 20px 20px 4px 20px;
        padding: 0.68rem 1.05rem;
        max-width: 78%;
        margin-left: auto;
        flex: 0 1 auto;
    }}
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {{
        display: none;
    }}
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarCustom"]) {{
        animation: slideInLeft 0.28s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) div[data-testid="stChatMessageContent"],
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarCustom"]) div[data-testid="stChatMessageContent"] {{
        background: transparent !important;
        color: var(--text) !important;
        line-height: 1.68;
        font-size: 0.96rem;
        padding-top: 0.1rem;
    }}

    /* ---- SHIMMER TYPING SKELETON ---- */
    .shimmer-box {{
        display: flex;
        flex-direction: column;
        gap: 0.45rem;
        padding: 0.35rem 0;
    }}
    .shimmer-label {{
        font-size: 0.82rem;
        color: var(--accent);
        font-weight: 600;
    }}
    .shimmer-line {{
        height: 11px;
        border-radius: 999px;
        background: linear-gradient(90deg, var(--surface) 25%, var(--surface-hover) 50%, var(--surface) 75%);
        background-size: 800px 100%;
        animation: shimmerSweep 1.3s infinite linear;
    }}

    /* ---- CHAT COMPOSER (FULL DARK/LIGHT FIX) ---- */
    div[data-testid="stChatInput"],
    div[data-testid="stChatInput"] > div,
    div[data-testid="stChatInput"] [data-baseweb="textarea"],
    div[data-testid="stChatInput"] [data-baseweb="base-input"] {{
        background-color: var(--surface) !important;
        color: var(--text) !important;
    }}
    div[data-testid="stChatInput"] {{
        border-radius: 26px !important;
        border: 1px solid var(--border) !important;
        box-shadow: var(--shadow) !important;
    }}
    div[data-testid="stChatInput"] textarea {{
        color: var(--text) !important;
        caret-color: var(--accent) !important;
    }}
    div[data-testid="stChatInput"] textarea::placeholder {{
        color: var(--muted) !important;
    }}
    div[data-testid="stChatInput"] button {{
        color: var(--accent) !important;
    }}
    div[data-testid="stChatInput"]:focus-within {{
        border-color: var(--accent) !important;
        box-shadow: 0 4px 22px rgba(16, 163, 127, 0.18) !important;
    }}

    /* ---- SOURCES & FEED CARDS ---- */
    .msg-meta {{
        font-size: 0.72rem;
        color: var(--muted);
        margin-top: 0.25rem;
    }}
    .source-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.65rem 0.88rem;
        margin-bottom: 0.48rem;
        font-size: 0.86rem;
        transition: border-color 0.16s ease, transform 0.16s ease;
    }}
    .source-card:hover {{
        border-color: var(--accent);
        transform: translateX(2px);
    }}
    .source-link {{
        color: var(--text) !important;
        text-decoration: none;
        font-weight: 600;
    }}
    .source-link:hover {{
        color: var(--accent) !important;
    }}
    .source-pill {{
        display: inline-block;
        background: var(--source-pill-bg);
        color: var(--source-pill-text);
        padding: 1px 8px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 600;
        margin-right: 5px;
    }}
    .score-pill {{
        display: inline-block;
        background: var(--accent-soft);
        color: var(--accent);
        padding: 1px 8px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 600;
        margin-right: 5px;
    }}
    .pub-pill {{
        font-size: 0.7rem;
        color: var(--muted);
    }}
    .feed-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.7rem;
        transition: border-color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
        animation: fadeSlideUp 0.28s ease-out;
    }}
    .feed-card:hover {{
        border-color: var(--accent);
        transform: translateY(-2px);
        box-shadow: var(--shadow);
    }}
    .feed-title {{
        font-size: 0.96rem;
        font-weight: 600;
        color: var(--text);
        margin: 0.4rem 0 0.25rem 0;
        line-height: 1.4;
    }}
    .feed-summary {{
        font-size: 0.85rem;
        color: var(--muted);
        line-height: 1.5;
        margin-bottom: 0.35rem;
    }}

    /* ---- SIDEBAR ---- */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarHeader"] {{
        background-color: var(--sidebar-bg) !important;
        color: var(--text) !important;
    }}
    section[data-testid="stSidebar"] {{
        border-right: 1px solid var(--border);
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
        padding-top: 0.85rem !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: var(--text);
    }}
    section[data-testid="stSidebar"] input {{
        background-color: var(--surface) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
    }}
    section[data-testid="stSidebar"] .stButton > button {{
        border: 1px solid transparent !important;
        background: transparent !important;
        color: var(--text) !important;
        border-radius: 11px !important;
        min-height: 38px !important;
        padding: 0.42rem 0.72rem !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        box-shadow: none !important;
        animation: none !important;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: var(--surface-hover) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
        transform: none !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: var(--accent-soft) !important;
        color: var(--accent) !important;
        border: 1px solid var(--accent-border) !important;
        font-weight: 600 !important;
        justify-content: flex-start !important;
    }}
    .st-key-sidebar_new_chat button {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        font-weight: 600 !important;
        margin-bottom: 0.3rem !important;
    }}
    .st-key-sidebar_new_chat button:hover {{
        border-color: var(--accent) !important;
        background-color: var(--surface-hover) !important;
    }}
    .st-key-theme_toggle button {{
        justify-content: center !important;
        padding: 0.42rem !important;
        border: 1px solid var(--border) !important;
        background-color: var(--surface) !important;
    }}
    .sidebar-brand-row {{
        display: flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--text);
        white-space: nowrap;
        padding: 0.3rem 0.15rem;
        letter-spacing: -0.015em;
    }}
    .sidebar-label {{
        font-size: 0.68rem;
        font-weight: 700;
        color: var(--muted) !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin: 0.9rem 0 0.35rem 0.35rem;
    }}

    /* ---- EXPANDERS, POPOVERS, INPUTS & SELECTS ---- */
    [data-testid="stExpander"] {{
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {{
        color: var(--text) !important;
    }}
    [data-testid="stPopoverBody"],
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"] {{
        background-color: var(--surface) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
    }}
    ul[data-baseweb="menu"] li:hover {{
        background-color: var(--surface-hover) !important;
    }}
    div[data-baseweb="select"] > div,
    [data-testid="stTextInput"] input {{
        background-color: var(--surface) !important;
        color: var(--text) !important;
        border-color: var(--border) !important;
        border-radius: 10px !important;
    }}
    [data-testid="stMetric"] {{
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
    }}
    [data-testid="stMetric"] label,
    [data-testid="stMetricValue"] {{
        color: var(--text) !important;
    }}

    /* ---- MOBILE RESPONSIVENESS ---- */
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-top: 3.4rem !important;
        }}
        .welcome-wrap {{
            margin: 1vh auto 0.9rem auto;
        }}
        div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) div[data-testid="stChatMessageContent"] {{
            max-width: 90%;
        }}
        .ticker-wrap {{
            display: none;
        }}
    }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- STATE INIT ----------------
if "active_user" not in st.session_state:
    st.session_state.active_user = "guest"
if "selected_categories" not in st.session_state:
    st.session_state.selected_categories = list(ALL_CATEGORIES)
if "active_view" not in st.session_state:
    st.session_state.active_view = "Chat"
if "target_view" in st.session_state:
    st.session_state.active_view = st.session_state.pop("target_view")
if "custom_api_key" not in st.session_state:
    st.session_state.custom_api_key = ""
if "refresh_nonce" not in st.session_state:
    st.session_state.refresh_nonce = 0

ensure_user_sessions_loaded(st.session_state.active_user)
if st.session_state.current_session_id not in st.session_state.sessions:
    st.session_state.current_session_id = next(iter(st.session_state.sessions.keys()))

current_session_id = st.session_state.current_session_id
current = st.session_state.sessions[current_session_id]

saved_key, key_source = get_gemini_api_key()
api_key = saved_key or st.session_state.custom_api_key

# Load shared cached pan-India + Rajasthan news & RAG index
with st.spinner("Syncing All-India & Rajasthan live news..."):
    raw_articles, rag_store, last_fetch_errors, last_fetch_time = get_live_news_bundle(
        tuple(RSS_FEEDS.keys()),
        limit_per_feed=10,
        refresh_nonce=st.session_state.refresh_nonce,
    )
news_loaded = bool(raw_articles)
top_highlights = extract_top_highlights(raw_articles, max_items=6)
raj_count = sum(1 for a in raw_articles if a.get("category") == "Rajasthan")
india_count = sum(1 for a in raw_articles if str(a.get("category", "")).startswith("India"))
active_sources_count = len({a["source"] for a in raw_articles}) if raw_articles else 0


# ---------------- SIDEBAR ----------------
with st.sidebar:
    c_brand, c_theme = st.columns([4.2, 1.3])
    with c_brand:
        st.markdown('<div class="sidebar-brand-row">⚡ <span>BharatPulse AI</span></div>', unsafe_allow_html=True)
    with c_theme:
        theme_icon = "☀️" if is_dark else "🌙"
        if st.button(theme_icon, key="theme_toggle", use_container_width=True, help="Switch Dark / Light mode"):
            st.session_state.theme_mode = "light" if is_dark else "dark"
            st.rerun()

    if st.button("✏️  New chat", key="sidebar_new_chat", use_container_width=True, help="Start a fresh chat"):
        start_new_chat(st.session_state.active_user)
        st.rerun()

    if not saved_key:
        key_label = "🟢 Gemini Key Connected" if api_key else "🔑 Add Gemini API Key"
        with st.expander(key_label, expanded=not bool(api_key)):
            entered_key = st.text_input(
                "Gemini API Key",
                value=st.session_state.custom_api_key,
                type="password",
                placeholder="Paste AIza... key here",
                help="Free key: aistudio.google.com/apikey",
                label_visibility="collapsed",
            )
            if entered_key.strip() != st.session_state.custom_api_key:
                st.session_state.custom_api_key = entered_key.strip()
            api_key = st.session_state.custom_api_key
            if not api_key:
                st.caption("Free key: aistudio.google.com/apikey")

    if st.button(
        "💬  Ask AI",
        use_container_width=True,
        type="primary" if st.session_state.active_view == "Chat" else "secondary",
    ):
        st.session_state.target_view = "Chat"
        st.rerun()
    if st.button(
        "🔥  Highlights & Live Feed",
        use_container_width=True,
        type="primary" if st.session_state.active_view == "Feed" else "secondary",
    ):
        st.session_state.target_view = "Feed"
        st.rerun()
    if st.button(
        "📊  Source Analytics",
        use_container_width=True,
        type="primary" if st.session_state.active_view == "Analytics" else "secondary",
    ):
        st.session_state.target_view = "Analytics"
        st.rerun()

    st.markdown('<p class="sidebar-label">Your chats</p>', unsafe_allow_html=True)
    sorted_sessions = sorted(
        st.session_state.sessions.items(),
        key=lambda x: x[1]["created"],
        reverse=True,
    )
    for sid, sdata in sorted_sessions:
        is_active = sid == current_session_id and st.session_state.active_view == "Chat"
        c_open, c_del = st.columns([5, 1])
        with c_open:
            if st.button(
                sdata["title"],
                key=f"hist_{sid}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.current_session_id = sid
                st.session_state.target_view = "Chat"
                st.rerun()
        with c_del:
            if len(sorted_sessions) > 1 and st.button("×", key=f"del_{sid}", help="Delete chat"):
                chat_store.delete_session(sid)
                del st.session_state.sessions[sid]
                if is_active:
                    st.session_state.current_session_id = next(iter(st.session_state.sessions.keys()))
                st.rerun()

    st.divider()

    if st.button("🔄  Refresh live news", use_container_width=True):
        st.session_state.refresh_nonce += 1
        st.rerun()

    if st.button(
        "📰  Today's Top Briefing",
        use_container_width=True,
        disabled=not news_loaded,
    ):
        st.session_state.pending_briefing = True
        st.session_state.target_view = "Chat"
        st.rerun()

    with st.popover("⚙️  Topic Filters & Status", use_container_width=True):
        if saved_key:
            st.success(f"Gemini key loaded from `{key_source}`")
        selected_cats = st.multiselect(
            "Filter News Categories",
            options=ALL_CATEGORIES,
            default=st.session_state.selected_categories,
        )
        st.session_state.selected_categories = selected_cats or list(ALL_CATEGORIES)
        if last_fetch_errors:
            st.caption("⚠️ Feed warnings:")
            for err in last_fetch_errors:
                st.caption(f"• {err}")

    if st.session_state.active_user == "guest":
        with st.popover("👤  Guest Account", use_container_width=True):
            tab_in, tab_up = st.tabs(["Log in", "Sign up"])
            with tab_in:
                l_email = st.text_input("Email", key="l_email")
                l_pw = st.text_input("Password", type="password", key="l_pw")
                if st.button("Log in", use_container_width=True, type="primary"):
                    ok, msg = auth.login(l_email, l_pw)
                    if ok:
                        st.session_state.active_user = l_email.strip().lower()
                        st.session_state.pop("loaded_user_id", None)
                        st.rerun()
                    else:
                        st.error(msg)
            with tab_up:
                s_email = st.text_input("Email", key="s_email")
                s_pw = st.text_input("Password (6+ chars)", type="password", key="s_pw")
                if st.button("Create account", use_container_width=True):
                    ok, msg = auth.signup(s_email, s_pw)
                    if ok:
                        st.session_state.active_user = s_email.strip().lower()
                        st.session_state.pop("loaded_user_id", None)
                        st.rerun()
                    else:
                        st.error(msg)
    else:
        with st.popover(f"🟢  {st.session_state.active_user}", use_container_width=True):
            st.caption("Chats are saved to your account.")
            if st.button("Log out", use_container_width=True):
                st.session_state.active_user = "guest"
                st.session_state.pop("loaded_user_id", None)
                st.rerun()


# ---------------- SLIM TOPBAR ----------------
badge_cls = "live" if news_loaded else ""
dot_html = '<span class="live-dot"></span>' if news_loaded else ""
badge_txt = (
    f"{len(raw_articles)} stories • {active_sources_count} feeds • {last_fetch_time}"
    if news_loaded
    else "Offline"
)

st.markdown(
    f"""
<div class="topbar">
    <div class="topbar-brand">⚡ BharatPulse AI <span class="topbar-sub">All-India & Rajasthan News</span></div>
    <div class="status-pill {badge_cls}">{dot_html}{html.escape(badge_txt)}</div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------- VIEW 1: CHAT ----------------
if st.session_state.active_view == "Chat":
    if not news_loaded:
        st.error("Could not load live feeds. Check your internet connection and click **Refresh live news**.")
    else:
        # Handle Today's Briefing trigger
        if st.session_state.pop("pending_briefing", False):
            now_str = datetime.now().strftime("%I:%M %p")
            prompt_label = "Aaj ki pure India aur Rajasthan ki sabse important news briefing do."
            if not current["messages"]:
                current["title"] = "Today's Top Briefing"
                chat_store.update_session_title(current_session_id, current["title"])

            current["messages"].append({"role": "user", "content": prompt_label, "time": now_str, "sources": []})
            chat_store.append_message(current_session_id, "user", prompt_label, now_str, [])

            with st.chat_message("user", avatar="🧑"):
                st.markdown(prompt_label)

            with st.chat_message("assistant", avatar="⚡"):
                prompt = build_briefing_prompt(raw_articles)
                preview_chunks = [
                    {"text": f"{a['title']}. {a.get('summary', '')}", "metadata": a, "score": 95.0}
                    for a in top_highlights[:5]
                ]
                briefing = st.write_stream(stream_gemini(prompt, api_key, retrieved_chunks=preview_chunks))

            ans_time = datetime.now().strftime("%I:%M %p")
            current["messages"].append({"role": "assistant", "content": briefing, "time": ans_time, "sources": []})
            chat_store.append_message(current_session_id, "assistant", briefing, ans_time, [])
            st.rerun()

        # Welcome Screen + Daily Highlights
        if not current["messages"]:
            ticker_items = [
                f"• [{html.escape(a['source'])}] {html.escape(a['title'][:90])}"
                for a in (top_highlights or raw_articles[:8])
            ]
            ticker_html = " &nbsp;&nbsp; ".join(ticker_items * 2)

            st.markdown(
                f"""
<div class="ticker-wrap">
    <span class="ticker-badge">Highlights</span>
    <div class="ticker-viewport">
        <div class="ticker-track">{ticker_html}</div>
    </div>
</div>
<div class="welcome-wrap">
    <div class="welcome-orb">⚡</div>
    <h1 class="welcome-title">Aaj Bharat aur Rajasthan ki badi khabrein</h1>
    <p class="welcome-sub">{len(raw_articles)} live stories across India ({india_count} National/States • {raj_count} Rajasthan • {active_sources_count} sources)</p>
    <div class="region-strip">
        <span class="region-chip">🇮🇳 National & Politics</span>
        <span class="region-chip">🏜️ All Rajasthan</span>
        <span class="region-chip">🏙️ Delhi • Mumbai • Bengaluru</span>
        <span class="region-chip">💼 Economy & Tech</span>
        <span class="region-chip">🏏 Sports & World</span>
    </div>
</div>
""",
                unsafe_allow_html=True,
            )

            starter_prompts = [
                ("🇮🇳 Pure India ki aaj ki sabse badi khabrein", "Pure India ki aaj ki sabse important national aur state news summarize karo"),
                ("🏜️ Pure Rajasthan ki aaj ki top news", "Pure Rajasthan (Jaipur, Jodhpur, Udaipur, Kota, Bikaner) ki aaj ki top news batao"),
                ("💼 Business, RBI, Tech & Startups update", "India economy, RBI, stock market aur technology ki aaj ki badi khabrein batao"),
                ("🏏 Sports, Cricket & World headlines", "India cricket, sports aur world news ki aaj ki top headlines batao"),
            ]
            cols = st.columns(2)
            for idx, (label, query_text) in enumerate(starter_prompts):
                with cols[idx % 2]:
                    if st.button(label, key=f"sugg_{idx}", use_container_width=True):
                        st.session_state.pending_query = query_text
                        st.rerun()

            # Prominent Daily Highlight Cards
            if top_highlights:
                st.markdown(
                    '<div class="section-heading">🔥 Today\'s Important Highlights</div>',
                    unsafe_allow_html=True,
                )
                h_cols = st.columns(2)
                for idx, h_art in enumerate(top_highlights[:4]):
                    h_title = html.escape(h_art.get("title", ""))
                    h_src = html.escape(h_art.get("source", ""))
                    h_cat = html.escape(h_art.get("category", "News"))
                    h_pub = html.escape(h_art.get("published", ""))
                    with h_cols[idx % 2]:
                        st.markdown(
                            f'<div class="highlight-card">'
                            f'<span class="highlight-badge">🔥 TOP</span>'
                            f'<span class="source-pill">{h_cat}</span>'
                            f'<div class="highlight-title">{h_title}</div>'
                            f'<div class="highlight-meta">{h_src}{" • " + h_pub if h_pub else ""}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        if st.button("Explain with AI →", key=f"hl_ask_{idx}", use_container_width=True):
                            st.session_state.pending_query = f"Is news ko detail mein explain karo: {h_art['title']}"
                            st.rerun()

        # Render Saved Messages
        for msg in current["messages"]:
            if msg["role"] == "user":
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar="⚡"):
                    st.markdown(msg["content"])
                    if msg.get("sources"):
                        render_sources_expander(msg["sources"])
                    if msg.get("time"):
                        st.markdown(f'<div class="msg-meta">{html.escape(msg["time"])}</div>', unsafe_allow_html=True)

        # Follow-up Chips
        if current["messages"] and current["messages"][-1]["role"] == "assistant":
            last_user_msg = next(
                (m["content"] for m in reversed(current["messages"]) if m["role"] == "user"),
                "",
            )
            followups = build_followup_chips(last_user_msg)
            f_cols = st.columns(len(followups))
            for idx, f_text in enumerate(followups):
                with f_cols[idx]:
                    if st.button(f"↪ {f_text}", key=f"followup_{len(current['messages'])}_{idx}", use_container_width=True):
                        st.session_state.pending_query = f_text
                        st.rerun()

        # Chat Composer
        user_query = st.chat_input("Ask anything about India, Rajasthan, or World news...")
        if "pending_query" in st.session_state:
            user_query = st.session_state.pop("pending_query")

        if user_query:
            now_str = datetime.now().strftime("%I:%M %p")
            if not current["messages"]:
                new_title = make_session_title(user_query)
                current["title"] = new_title
                chat_store.update_session_title(current_session_id, new_title)

            current["messages"].append({"role": "user", "content": user_query, "time": now_str, "sources": []})
            chat_store.append_message(current_session_id, "user", user_query, now_str, [])

            with st.chat_message("user", avatar="🧑"):
                st.markdown(user_query)

            with st.chat_message("assistant", avatar="⚡"):
                status_slot = st.empty()
                status_slot.markdown(
                    """
<div class="shimmer-box">
    <div class="shimmer-label">⚡ Scanning All-India & Rajasthan live sources...</div>
    <div class="shimmer-line" style="width:88%;"></div>
    <div class="shimmer-line" style="width:72%;"></div>
    <div class="shimmer-line" style="width:54%;"></div>
</div>
""",
                    unsafe_allow_html=True,
                )
                prior_history = current["messages"][:-1]
                retrieval_query = build_retrieval_query(user_query, prior_history)
                active_cats = (
                    None
                    if set(st.session_state.selected_categories) == set(ALL_CATEGORIES)
                    else st.session_state.selected_categories
                )
                retrieved = rag_store.retrieve(
                    retrieval_query,
                    top_k=7,
                    categories=active_cats,
                )
                prompt = build_answer_prompt(user_query, retrieved, chat_history=prior_history)
                sources_payload = format_sources_payload(retrieved)
                status_slot.empty()

                answer = st.write_stream(
                    stream_gemini(prompt, api_key, retrieved_chunks=retrieved)
                )
                render_sources_expander(sources_payload)

            ans_time = datetime.now().strftime("%I:%M %p")
            current["messages"].append({
                "role": "assistant",
                "content": answer,
                "time": ans_time,
                "sources": sources_payload,
            })
            chat_store.append_message(current_session_id, "assistant", answer, ans_time, sources_payload)
            st.rerun()

# ---------------- VIEW 2: HIGHLIGHTS & LIVE FEED ----------------
elif st.session_state.active_view == "Feed":
    st.markdown("#### 🔥 Today's Highlights & All-India Live Feed")
    if not raw_articles:
        st.info("No articles loaded yet.")
    else:
        if top_highlights:
            with st.expander(f"🔥 Today's {len(top_highlights)} Must-Read Highlights", expanded=True):
                for idx, h_art in enumerate(top_highlights):
                    h_title = html.escape(h_art.get("title", ""))
                    h_src = html.escape(h_art.get("source", ""))
                    h_cat = html.escape(h_art.get("category", "News"))
                    h_pub = html.escape(h_art.get("published", ""))
                    c_h, c_hb = st.columns([5, 1])
                    with c_h:
                        st.markdown(
                            f'<div class="highlight-card">'
                            f'<span class="highlight-badge">🔥 IMPORTANT</span>'
                            f'<span class="source-pill">{h_cat}</span>'
                            f'<span class="pub-pill">{h_src}{" • " + h_pub if h_pub else ""}</span>'
                            f'<div class="highlight-title">{h_title}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    with c_hb:
                        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                        if st.button("Ask AI", key=f"feed_hl_{idx}", use_container_width=True):
                            st.session_state.pending_query = f"Explain this important news: {h_art['title']}"
                            st.session_state.target_view = "Chat"
                            st.rerun()

        c_search, c_cat = st.columns([2, 1])
        with c_search:
            search_term = st.text_input(
                "Search city or keyword",
                placeholder="Search Delhi, Mumbai, Jaipur, RBI, cricket, ISRO...",
                label_visibility="collapsed",
            ).strip().lower()
        with c_cat:
            feed_cat = st.selectbox(
                "Category",
                options=["All"] + ALL_CATEGORIES,
                index=0,
                label_visibility="collapsed",
            )

        filtered = [
            art for art in raw_articles
            if (feed_cat == "All" or art.get("category") == feed_cat)
            and (
                not search_term
                or search_term in art.get("title", "").lower()
                or search_term in art.get("summary", "").lower()
                or search_term in art.get("source", "").lower()
            )
        ]
        st.caption(f"Showing {len(filtered)} of {len(raw_articles)} live articles")

        for idx, art in enumerate(filtered[:60]):
            title_esc = html.escape(art.get("title", ""))
            summary_esc = html.escape(art.get("summary", "")[:220])
            source_esc = html.escape(art.get("source", "Unknown"))
            cat_esc = html.escape(art.get("category", "General"))
            pub_esc = html.escape(art.get("published", ""))
            link = (art.get("link") or "").strip()

            pub_html = f'<span class="pub-pill">• {pub_esc}</span>' if pub_esc else ""
            summary_html = f'<div class="feed-summary">{summary_esc}</div>' if summary_esc else ""
            link_html = (
                f'<a href="{html.escape(link, quote=True)}" target="_blank" rel="noopener noreferrer" '
                f'style="font-size:0.8rem;font-weight:600;color:#10A37F;text-decoration:none;">Read full article ↗</a>'
                if link.startswith(("http://", "https://"))
                else ""
            )

            col_card, col_btn = st.columns([5, 1])
            with col_card:
                st.markdown(
                    f'<div class="feed-card">'
                    f'<span class="source-pill">{source_esc}</span>'
                    f'<span class="status-pill" style="font-size:0.7rem;padding:1px 8px;">{cat_esc}</span> '
                    f'{pub_html}'
                    f'<div class="feed-title">{title_esc}</div>'
                    f'{summary_html}'
                    f'{link_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with col_btn:
                st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
                if st.button("Ask AI", key=f"ask_feed_{idx}", use_container_width=True):
                    st.session_state.pending_query = f"Summarize and explain in detail: {art['title']}"
                    st.session_state.target_view = "Chat"
                    st.rerun()

# ---------------- VIEW 3: SOURCE ANALYTICS ----------------
elif st.session_state.active_view == "Analytics":
    st.markdown("#### 📊 Pan-India & Source Coverage Analytics")
    if not raw_articles:
        st.info("Fetch live news first to view source analytics.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Stories", len(raw_articles))
        m2.metric("India Feeds", india_count)
        m3.metric("Rajasthan", raj_count)
        m4.metric("Live Sources", active_sources_count)

        src_counts: dict[str, int] = {}
        cat_counts: dict[str, int] = {}
        for art in raw_articles:
            s = art.get("source", "Unknown")
            c = art.get("category", "General")
            src_counts[s] = src_counts.get(s, 0) + 1
            cat_counts[c] = cat_counts.get(c, 0) + 1

        st.subheader("Articles by Source")
        st.bar_chart(src_counts)
        st.subheader("Articles by Category")
        st.bar_chart(cat_counts)
