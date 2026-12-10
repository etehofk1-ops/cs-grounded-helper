"""기본 검색: 문단 단위 BM25. 한국어는 공백 단어 + 글자 2-gram."""
import re
import time
from functools import lru_cache

from rank_bm25 import BM25Okapi

from app import corpus

_WORD_RE = re.compile(r"[0-9A-Za-z가-힣]+")


def tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for w in _WORD_RE.findall(text.lower()):
        toks.append(w)
        if len(w) > 2:
            toks.extend(w[i:i + 2] for i in range(len(w) - 1))
    return toks


@lru_cache(maxsize=1)
def _bm25():
    paras = corpus.load()
    docs = [tokenize(f'{p["title"]} {p["text"]}') for p in paras]
    return BM25Okapi(docs), [p["id"] for p in paras]


def retrieve(query: str, top_k: int = 5) -> dict:
    t0 = time.perf_counter()
    bm, ids = _bm25()
    scores = bm.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:top_k]
    hits = [{"id": ids[i], "score": round(float(scores[i]), 3)} for i in order]
    return {
        "retriever": "basic",
        "ids": [h["id"] for h in hits],
        "hits": hits,
        "passages": [corpus.get(h["id"]) for h in hits],
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "command": f"BM25Okapi(paragraphs=71, tokens=word+char2gram).top_k({top_k})",
    }
