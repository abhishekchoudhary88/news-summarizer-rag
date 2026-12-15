"""
RAG Pipeline
------------
Handles article chunking, local sentence embeddings, normalized FAISS cosine
similarity search, and bilingual English/Hindi hybrid retrieval for Rajasthan,
India, and global news.
"""

import re
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "about", "what", "tell", "me", "more", "news",
    "today", "latest", "pure", "poori", "sabhi", "kya", "hai", "ke", "ka",
    "ki", "ko", "mein", "me", "se", "batao", "bata", "aur", "par", "ye", "wo",
    "chahiye", "batana", "update", "updates", "headlines", "summary",
}

# Bilingual English <-> Hindi bridge for India states, cities, Rajasthan districts & news topics
_BILINGUAL_PAIRS = [
    ("india", "भारत"),
    ("delhi", "दिल्ली"),
    ("mumbai", "मुंबई"),
    ("maharashtra", "महाराष्ट्र"),
    ("gujarat", "गुजरात"),
    ("ahmedabad", "अहमदाबाद"),
    ("lucknow", "लखनऊ"),
    ("noida", "नोएडा"),
    ("bihar", "बिहार"),
    ("patna", "पटना"),
    ("bengaluru", "बेंगलुरु"),
    ("hyderabad", "हैदराबाद"),
    ("chennai", "चेन्नई"),
    ("kolkata", "कोलकाता"),
    ("bhopal", "भोपाल"),
    ("indore", "इंदौर"),
    ("punjab", "पंजाब"),
    ("haryana", "हरियाणा"),
    ("kashmir", "कश्मीर"),
    ("assam", "असम"),
    ("odisha", "ओडिशा"),
    ("kerala", "केरल"),
    ("parliament", "संसद"),
    ("supreme court", "सुप्रीम कोर्ट"),
    ("rbi", "आरबीआई"),
    ("isro", "इसरो"),
    ("modi", "मोदी"),
    ("cricket", "क्रिकेट"),
    ("rajasthan", "राजस्थान"),
    ("jaipur", "जयपुर"),
    ("jodhpur", "जोधपुर"),
    ("udaipur", "उदयपुर"),
    ("kota", "कोटा"),
    ("bikaner", "बीकानेर"),
    ("ajmer", "अजमेर"),
    ("alwar", "अलवर"),
    ("sikar", "सीकर"),
    ("bharatpur", "भरतपुर"),
    ("bhilwara", "भीलवाड़ा"),
    ("pali", "पाली"),
    ("nagaur", "नागौर"),
    ("churu", "चूरू"),
    ("jhunjhunu", "झुंझुनू"),
    ("ganganagar", "गंगानगर"),
    ("hanumangarh", "हनुमानगढ़"),
    ("barmer", "बाड़मेर"),
    ("jaisalmer", "जैसलमेर"),
    ("banswara", "बांसवाड़ा"),
    ("dungarpur", "डूंगरपुर"),
    ("chittorgarh", "चित्तौड़गढ़"),
    ("tonk", "टोंक"),
    ("bundi", "बूंदी"),
    ("jhalawar", "झालावाड़"),
    ("dausa", "दौसा"),
    ("karauli", "करौली"),
    ("dholpur", "धौलपुर"),
    ("sirohi", "सिरोही"),
    ("jalore", "जालोर"),
    ("rajsamand", "राजसमंद"),
    ("pratapgarh", "प्रतापगढ़"),
    ("baran", "बारां"),
    ("weather", "मौसम"),
    ("rain", "बारिश"),
    ("exam", "परीक्षा"),
    ("police", "पुलिस"),
    ("budget", "बजट"),
    ("farmer", "किसान"),
    ("farmers", "किसानों"),
    ("cm", "मुख्यमंत्री"),
    ("election", "चुनाव"),
    ("gold", "सोना"),
    ("silver", "चांदी"),
    ("water", "पानी"),
    ("electricity", "बिजली"),
    ("highway", "हाईवे"),
    ("railway", "रेलवे"),
    ("school", "स्कूल"),
    ("college", "कॉलेज"),
]

_ALIAS_MAP: dict[str, set[str]] = {}
for en, hi in _BILINGUAL_PAIRS:
    _ALIAS_MAP.setdefault(en, set()).add(hi)
    _ALIAS_MAP.setdefault(hi, set()).add(en)


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9\u0900-\u097f]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def _expand_bilingual_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for tok in tokens:
        if tok in _ALIAS_MAP:
            expanded.update(_ALIAS_MAP[tok])
    return expanded


class NewsRAGStore:
    def __init__(self, model=None):
        self.model = model if model is not None else SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = None
        self.chunks: list[str] = []
        self.chunk_metadata: list[dict] = []

    @staticmethod
    def chunk_article(article: dict, chunk_size: int = 220, overlap: int = 40) -> list[str]:
        """
        Split an article into word-level overlapping chunks.
        Short articles remain a single clean chunk.
        """
        title = (article.get("title") or "").strip()
        summary = (article.get("summary") or "").strip()
        text = f"{title}. {summary}".strip() if summary else title
        if not text:
            return []

        words = text.split()
        if len(words) <= chunk_size or chunk_size <= 0:
            return [text]

        step = max(1, chunk_size - max(0, overlap))
        chunks = []
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            chunks.append(" ".join(window))
            if start + chunk_size >= len(words):
                break
        return chunks

    def build_index(self, articles: list[dict]) -> None:
        """Chunk articles, compute normalized embeddings, and build FAISS IP index."""
        self.chunks = []
        self.chunk_metadata = []
        self.index = None

        for article in articles:
            for chunk_text in self.chunk_article(article):
                self.chunks.append(chunk_text)
                self.chunk_metadata.append({
                    "source": article.get("source", "Unknown"),
                    "category": article.get("category", "General"),
                    "link": article.get("link", ""),
                    "title": article.get("title", ""),
                    "published": article.get("published", ""),
                    "published_ts": article.get("published_ts", 0.0),
                })

        if not self.chunks:
            return

        embeddings = self.model.encode(
            self.chunks,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype="float32")

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
        categories: list[str] | None = None,
        sources: list[str] | None = None,
    ) -> list[dict]:
        """
        Retrieve top_k unique articles using normalized cosine similarity plus
        bilingual English/Hindi lexical matching.
        """
        if self.index is None or not self.chunks or not query or not query.strip():
            return []

        query_embedding = self.model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        query_embedding = np.asarray(query_embedding, dtype="float32")

        # Scan broader candidate pool so bilingual Hindi/English matches aren't missed
        candidate_k = min(len(self.chunks), max(top_k * 10, 60))
        similarities, indices = self.index.search(query_embedding, candidate_k)

        raw_tokens = _tokenize_keywords(query)
        expanded_tokens = _expand_bilingual_tokens(raw_tokens)
        allowed_categories = set(categories) if categories else None
        allowed_sources = set(sources) if sources else None

        best_by_title: dict[str, dict] = {}
        for sim, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue

            meta = self.chunk_metadata[idx]
            if allowed_categories and meta.get("category") not in allowed_categories:
                continue
            if allowed_sources and meta.get("source") not in allowed_sources:
                continue

            semantic_pct = max(0.0, min(100.0, float(sim) * 100.0))

            lexical_boost = 0.0
            if expanded_tokens:
                chunk_text_full = f"{self.chunks[idx]} {meta.get('source', '')} {meta.get('category', '')}"
                chunk_tokens = _tokenize_keywords(chunk_text_full)
                matched = sum(1 for tok in raw_tokens if tok in chunk_tokens or any(a in chunk_tokens for a in _ALIAS_MAP.get(tok, ())))
                overlap = matched / len(raw_tokens) if raw_tokens else 0.0
                lexical_boost = overlap * 32.0

            combined_score = round(min(100.0, semantic_pct * 0.85 + lexical_boost), 1)
            if combined_score < min_score:
                continue

            title_key = meta.get("title") or self.chunks[idx]
            existing = best_by_title.get(title_key)
            if existing is None or combined_score > existing["score"]:
                best_by_title[title_key] = {
                    "text": self.chunks[idx],
                    "metadata": meta,
                    "score": combined_score,
                }

        # Also catch direct keyword matches in Hindi/English even if MiniLM missed them
        if raw_tokens:
            for idx, meta in enumerate(self.chunk_metadata):
                if allowed_categories and meta.get("category") not in allowed_categories:
                    continue
                if allowed_sources and meta.get("source") not in allowed_sources:
                    continue
                title_key = meta.get("title") or self.chunks[idx]
                if title_key in best_by_title:
                    continue
                chunk_text_full = f"{self.chunks[idx]} {meta.get('source', '')} {meta.get('category', '')}"
                chunk_tokens = _tokenize_keywords(chunk_text_full)
                matched = sum(
                    1 for tok in raw_tokens
                    if tok in chunk_tokens or any(a in chunk_tokens for a in _ALIAS_MAP.get(tok, ()))
                )
                if matched > 0:
                    score = round(min(92.0, 38.0 + (matched / len(raw_tokens)) * 45.0), 1)
                    if score >= min_score:
                        best_by_title[title_key] = {
                            "text": self.chunks[idx],
                            "metadata": meta,
                            "score": score,
                        }

        results = sorted(
            best_by_title.values(),
            key=lambda item: (item["score"], item["metadata"].get("published_ts", 0.0)),
            reverse=True,
        )
        return results[:top_k]
