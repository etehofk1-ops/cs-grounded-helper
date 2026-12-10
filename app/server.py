"""근거 상담 도우미 웹 서버 (명세 B).

python -m app.server  ->  http://127.0.0.1:8765
백엔드(app.pipeline, app.corpus)는 명세 A 담당. 아직 없으면 503 을 돌려 준다.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
UI = Path(__file__).resolve().parent / "ui"
DOCS = ROOT / "data" / "policy_docs"
COMPARE = ROOT / "logs" / "compare.json"

app = FastAPI(title="근거 상담 도우미")


class DraftIn(BaseModel):
    question: str
    retriever: str = "autorag"


class VerifyIn(BaseModel):
    question: str
    draft: dict[str, Any]
    retriever: str = "autorag"


def _backend():
    """pipeline 을 불러온다. 실패하면 (None, 이유)."""
    try:
        from app import pipeline  # noqa: WPS433
        return pipeline, None
    except Exception as e:  # 백엔드가 아직 없거나 깨짐
        return None, f"{type(e).__name__}: {e}"


def _unavailable(why: str) -> JSONResponse:
    return JSONResponse({"error": "backend_unavailable", "detail": why}, status_code=503)


@app.get("/")
def index():
    return FileResponse(UI / "index.html", media_type="text/html; charset=utf-8")


def _split(res):
    """A 의 함수는 (out, rec) 튜플을 돌려준다. dict 하나여도 받는다."""
    if isinstance(res, tuple) and len(res) == 2:
        out, rec = res
        return dict(out), ([rec] if isinstance(rec, dict) else list(rec or []))
    out = dict(res)
    return out, list(out.pop("qwen_calls", []) or [])


@app.post("/api/draft")
def api_draft(body: DraftIn):
    pipeline, why = _backend()
    if pipeline is None or not hasattr(pipeline, "draft") or not hasattr(pipeline, "search"):
        return _unavailable(why or "pipeline.search/draft 없음")
    try:
        t0 = time.perf_counter()
        sr = pipeline.search(body.question, body.retriever)
        passages = sr.get("passages") or []
        out, calls = _split(pipeline.draft(body.question, passages))
        cmd = sr.get("command") or ""
        out.update({
            "qwen_calls": calls,
            "retrieval": {"name": sr.get("retriever", body.retriever), "ms": sr.get("ms"),
                          "ids": sr.get("ids", []), "command": cmd},
            "passages": passages,
            "timings": {"search_ms": sr.get("ms"), "draft_ms": sum((c.get("ms") or 0) for c in calls),
                        "total_ms": round((time.perf_counter() - t0) * 1000, 1)},
        })
        return out
    except Exception as e:
        return JSONResponse({"error": "draft_failed", "detail": f"{type(e).__name__}: {e}"}, status_code=500)


def _passages_for(draft: dict) -> list:
    if isinstance(draft.get("passages"), list) and draft["passages"]:
        return draft["passages"]
    ids = (draft.get("retrieval") or {}).get("ids") or draft.get("cited_ids") or []
    return [p for p in (_passage(i) for i in ids) if p]


@app.post("/api/verify")
def api_verify(body: VerifyIn):
    pipeline, why = _backend()
    if pipeline is None or not hasattr(pipeline, "verify"):
        return _unavailable(why or "pipeline.verify 없음")
    try:
        t0 = time.perf_counter()
        passages = _passages_for(body.draft)
        draft_core = {k: body.draft.get(k) for k in ("answer", "cited_ids", "confidence")}
        out, calls = _split(pipeline.verify(body.question, draft_core, passages))
        out["qwen_calls"] = calls
        out["timings"] = {"total_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return out
    except Exception as e:
        return JSONResponse({"error": "verify_failed", "detail": f"{type(e).__name__}: {e}"}, status_code=500)


# ---- 문단 원문 ---------------------------------------------------------
_TAG = re.compile(r"^\[([A-Z]{2}-\d{2})\]\s*(.*)$")
_local_cache: dict[str, dict] | None = None


def _doc_label(path: Path) -> str:
    # "06_상품별_특약.md" -> "06 상품별 특약"
    return path.stem.replace("_", " ")


def _local_index() -> dict[str, dict]:
    """corpus 가 없을 때만 쓰는 예비 파서."""
    global _local_cache
    if _local_cache is None:
        idx: dict[str, dict] = {}
        for f in sorted(DOCS.glob("*.md")):
            for line in f.read_text(encoding="utf-8").splitlines():
                m = _TAG.match(line.strip())
                if m:
                    idx[m.group(1)] = {"id": m.group(1), "doc": _doc_label(f), "text": m.group(2)}
        _local_cache = idx
    return _local_cache


def _passage(pid: str) -> dict | None:
    try:
        from app import corpus  # noqa: WPS433
        p = corpus.get(pid)
        if p:
            if not isinstance(p, dict):
                p = dict(getattr(p, "__dict__", {}))
            doc = p.get("doc") or ""
            if isinstance(doc, str) and doc.endswith(".md"):
                doc = _doc_label(Path(doc))
            return {"id": pid, "doc": doc or p.get("title", ""), "title": p.get("title", ""), "text": p.get("text", "")}
    except Exception:
        pass
    return _local_index().get(pid)


@app.get("/api/passage/{pid}")
def api_passage(pid: str):
    p = _passage(pid.upper())
    if not p:
        return JSONResponse({"error": "not_found", "id": pid}, status_code=404)
    return p


@app.get("/api/compare")
def api_compare():
    if COMPARE.exists():
        try:
            return json.loads(COMPARE.read_text(encoding="utf-8"))
        except Exception as e:
            return JSONResponse({"error": "bad_compare_json", "detail": str(e)}, status_code=500)
    return {}


@app.post("/api/reset")
def api_reset():
    return {"ok": True}


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")


if __name__ == "__main__":
    main()
