"""근거 상담 도우미 웹 서버 (명세 B).

python -m app.server  ->  http://127.0.0.1:8765
백엔드(app.pipeline, app.corpus)는 명세 A 담당. 아직 없으면 503 을 돌려 준다.
"""
from __future__ import annotations

import json
import re
import shlex
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
UI = Path(__file__).resolve().parent / "ui"
DOCS = ROOT / "data" / "policy_docs"
COMPARE = Path(__import__("os").getenv("COMPARE_JSON", str(ROOT / "logs" / "compare.json")))  # 시험용으로만 바꿈
AGENT_STREAM_DIR = ROOT / "logs" / "agent_stream"   # live 실행 기록(진행 줄 포함) — 기록 재생에 씀
QUESTIONS = ROOT / "data" / "test_questions.csv"

app = FastAPI(title="근거 상담 도우미")

MAX_Q = 300  # 질문 길이 상한(바깥 체험 주소 남용 막기)


def _clean_q(q: str) -> str:
    """질문 길이를 자르고, '-'로 시작하면 CLI 옵션으로 읽히지 않게 앞에 글자를 붙인다."""
    q = (q or "").strip()[:MAX_Q]
    return "질문: " + q if q.startswith("-") else q


def _is_public(request: Request) -> bool:
    """Cloudflare 터널로 들어온 요청(바깥 체험 주소)인지."""
    h = request.headers
    return bool(h.get("cf-connecting-ip")) or h.get("host", "").endswith("trycloudflare.com")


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
def api_draft(body: DraftIn, request: Request):
    body.question = _clean_q(body.question)
    if _is_public(request) and body.retriever not in ("basic", "basic20", "autorag"):
        return JSONResponse({"error": "바깥 체험 주소에서는 AutoRAG Agent·합친 검색 실행을 막아 두었어요. "
                                      "기본 검색(AutoRAG lite)으로 질문해 주세요."}, status_code=403)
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


_PID = re.compile(r"^[A-Z]{2}-\d{2}$")
MAX_VERIFY_IDS = 30      # 검색기가 돌려주는 문단 수(basic20 = 20)보다 넉넉히
MAX_DRAFT_ANSWER = 2000  # 검증에 넘길 초안 답 길이 상한


def _passages_for(draft: dict) -> list:
    """검증 근거는 서버 문서에서 id로 다시 꺼낸다.

    화면이 보낸 draft["passages"]의 글은 쓰지 않는다. 그 글을 믿으면 지어낸 근거를
    끼워 넣어 '근거 있음' 판정을 받을 수 있다. 검색기도 같은 corpus.get(id) 문단을
    초안에 넘기므로, id로 다시 꺼내면 초안이 본 문단과 같다.
    """
    from app import corpus  # noqa: WPS433

    ids = (draft.get("retrieval") or {}).get("ids") or draft.get("cited_ids") or []
    out: list = []
    seen: set[str] = set()
    for i in ids if isinstance(ids, list) else []:
        pid = str(i).strip().upper()
        if pid in seen or not _PID.match(pid):
            continue
        p = corpus.get(pid)
        if p:
            out.append(p)
            seen.add(pid)
        if len(out) >= MAX_VERIFY_IDS:
            break
    return out


@app.post("/api/verify")
def api_verify(body: VerifyIn):
    body.question = _clean_q(body.question)
    pipeline, why = _backend()
    if pipeline is None or not hasattr(pipeline, "verify"):
        return _unavailable(why or "pipeline.verify 없음")
    try:
        t0 = time.perf_counter()
        passages = _passages_for(body.draft)
        if not passages:
            return JSONResponse({"error": "no_passages", "detail": "검증할 근거 문단 id가 없어요. 다시 질문해 주세요."},
                                status_code=400)
        draft_core = {k: body.draft.get(k) for k in ("answer", "cited_ids", "confidence")}
        draft_core["answer"] = str(draft_core.get("answer") or "")[:MAX_DRAFT_ANSWER]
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


# ---- 화면 머리 정보(모델 이름 등, 키 없음) ------------------------------
def _autorag_version() -> str:
    try:
        from app import config  # noqa: WPS433
        cli = Path(config.AUTORAG_BIN).resolve()          # .../@autorag/librarian/dist/cli/index.js
        for parent in cli.parents:
            pj = parent / "package.json"
            if pj.exists():
                meta = json.loads(pj.read_text(encoding="utf-8"))
                return f"{meta.get('name', 'autorag')} {meta.get('version', '')}".strip()
    except Exception:
        pass
    return ""


@app.get("/api/info")
def api_info():
    try:
        from app import config  # noqa: WPS433
        return {"fast_model": config.QWEN_FAST_MODEL, "model": config.QWEN_MODEL,
                "verify_thinking": config.QWEN_VERIFY_THINKING, "autorag": _autorag_version(),
                "demo_live": config.DEMO_LIVE}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---- 문서 갱신 시연 (DEMO_LIVE=1 일 때만 켬) ------------------------------
# 상담원 판단을 demo_live/docs 사본에 한 문단 덧붙이고 lite 색인을 새로 고친다.
# 평가 정본(data/policy_docs)·평가용 lite 홈은 건드리지 않는다(app/demo_live.py).
def _register_demo_live():
    try:
        from app import config  # noqa: WPS433
    except Exception:
        return
    if not config.DEMO_LIVE:
        return
    from app import demo_live  # noqa: WPS433

    if not demo_live.is_ready():
        demo_live.setup()

    def _fail(kind: str, e: Exception) -> JSONResponse:
        return JSONResponse({"error": kind, "detail": f"{type(e).__name__}: {e}"}, status_code=500)

    @app.get("/api/demo/status")
    def api_demo_status():
        return demo_live.status()

    @app.post("/api/demo/add_rule")
    def api_demo_add_rule():
        try:
            return demo_live.add_rule()
        except Exception as e:  # noqa: BLE001
            return _fail("add_rule_failed", e)

    @app.post("/api/demo/reset")
    def api_demo_reset():
        try:
            return demo_live.reset()
        except Exception as e:  # noqa: BLE001
            return _fail("reset_failed", e)


_register_demo_live()


# ---- AutoRAG Agent 실시간 실행 (SSE) ------------------------------------
_qid_cache: dict[str, str] | None = None


def _qid_for(question: str) -> str | None:
    """평가셋 질문과 글자가 같으면 그 id(기록 재생용)."""
    global _qid_cache
    if _qid_cache is None:
        import csv
        _qid_cache = {}
        try:
            with QUESTIONS.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    _qid_cache[row["질문"].strip()] = row["id"]
        except Exception:
            pass
    return _qid_cache.get((question or "").strip())


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _hhmm(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def _stamp_hhmm(stem: str) -> str | None:
    """'H01_20261210_132812' -> '13:28' (파일을 나중에 고쳐도 실행 시각은 이름에 남는다)."""
    m = re.search(r"_(\d{8})_(\d{2})(\d{2})\d{2}$", stem)
    return f"{m.group(2)}:{m.group(3)}" if m else None


def _runlog_hhmm(qid: str) -> str | None:
    """logs/agent_raw/_run.log 의 그 문항 실행 끝 시각(파일 mtime 은 뒤에 다시 쓰면 바뀐다)."""
    log = ROOT / "logs" / "agent_raw" / "_run.log"
    try:
        hit = None
        for line in log.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(\d{2}):(\d{2}):\d{2} (\S+) exit=", line)
            if m and m.group(3) == qid:
                hit = f"{m.group(1)}:{m.group(2)}"
        return hit
    except Exception:
        return None


def _cached_record(qid: str | None) -> dict | None:
    """기록 재생할 것: 화면 live 실행 기록(진행 줄 있음)을 먼저, 없으면 60문항 미리 돌린 logs/agent_raw.
    돌려주는 sr 은 retrieve_agent 결과와 같은 모양."""
    if not qid:
        return None
    from app import corpus, retrieve_agent as ra  # noqa: WPS433

    recs = sorted(AGENT_STREAM_DIR.glob(f"{qid}_*.json")) if AGENT_STREAM_DIR.exists() else []
    for f in reversed(recs):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
            sr = dict(r["sr"])
            sr["mode"] = "cached"
            sr["passages"] = [x for x in (corpus.get(i) for i in sr.get("ids", [])) if x]
            return {"sr": sr, "progress": r.get("progress") or [], "command": r.get("command", ""),
                    "ms": sr.get("ms"), "source": f"logs/agent_stream/{f.name}",
                    "recorded_at": _stamp_hhmm(f.stem) or _hhmm(f.stat().st_mtime)}
        except Exception:
            continue
    raw = ROOT / "logs" / "agent_raw" / f"{qid}.json"
    if raw.exists():
        try:
            sr = ra.retrieve_cached(qid)
        except Exception:
            return None
        try:
            r = json.loads(raw.read_text(encoding="utf-8"))
        except Exception:
            r = {}
        cmd = "autorag search " + shlex.quote(r.get("question", "")) + " --json " + " ".join(r.get("flags") or [])
        sr["command"] = cmd
        return {"sr": sr, "progress": [], "progress_lines": r.get("progress_lines"), "command": cmd,
                "ms": sr.get("ms"), "source": f"logs/agent_raw/{qid}.json", "recorded_at": _runlog_hhmm(qid) or _hhmm(raw.stat().st_mtime)}
    return None


def _save_live(qid: str | None, question: str, command: str, progress: list, sr: dict):
    try:
        AGENT_STREAM_DIR.mkdir(parents=True, exist_ok=True)
        f = AGENT_STREAM_DIR / f"{qid or 'Q'}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        keep = {k: sr.get(k) for k in ("retriever", "ids", "results", "agent_answer", "progress", "ms", "command")}
        f.write_text(json.dumps({"id": qid, "question": question, "command": command, "progress": progress, "sr": keep},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass


def _agent_events(question: str, qid: str | None, mode: str):
    import queue
    import threading

    pipeline, why = _backend()
    if pipeline is None:
        yield _sse("error", {"stage": "backend", "detail": why})
        return
    from app import retrieve_agent as ra  # noqa: WPS433

    t0 = time.perf_counter()
    elapsed = lambda: round(time.perf_counter() - t0, 1)  # noqa: E731
    if mode == "cached":
        rec = _cached_record(qid)
        if rec is None:
            yield _sse("error", {"stage": "search", "detail": f"기록 없음(qid={qid}). live 로 실행하세요."})
            return
        yield _sse("start", {"mode": "cached", "command": rec.get("command", ""), "qid": qid,
                             "recorded_at": rec.get("recorded_at"), "recorded_ms": rec.get("ms"),
                             "source": rec.get("source"), "progress_saved": bool(rec.get("progress")),
                             "progress_lines": rec.get("progress_lines")})
        for p in rec.get("progress") or []:
            time.sleep(0.3)
            yield _sse("progress", {"t": p.get("t"), "text": p.get("text", ""), "raw": p.get("raw", "")})
        time.sleep(0.3)
        sr = rec["sr"]
    else:
        command = ra.live_command(question)
        yield _sse("start", {"mode": "live", "command": command, "qid": qid})
        q: "queue.Queue[tuple]" = queue.Queue()
        stop = threading.Event()
        box: dict = {}
        progress_log: list = []

        def on_progress(text: str, raw: str):
            if stop.is_set():
                raise RuntimeError("client gone")
            item = {"t": elapsed(), "text": text, "raw": raw}
            progress_log.append(item)
            q.put(("p", item))

        def work():
            try:
                box["sr"] = ra.retrieve_live(question, on_progress=on_progress)
            except Exception as e:  # noqa: BLE001
                box["err"] = f"{type(e).__name__}: {e}"
            finally:
                q.put(("end", None))

        threading.Thread(target=work, daemon=True).start()
        try:
            while True:
                try:
                    kind, item = q.get(timeout=1.0)
                except queue.Empty:
                    yield _sse("tick", {"t": elapsed()})
                    continue
                if kind == "end":
                    break
                yield _sse("progress", item)
        finally:
            stop.set()
        if "err" in box:
            yield _sse("error", {"stage": "search", "detail": box["err"], "t": elapsed()})
            return
        sr = box["sr"]
        _save_live(qid, question, command, progress_log, sr)

    passages = sr.get("passages") or []
    yield _sse("search", {"mode": sr.get("mode"), "ms": sr.get("ms"), "ids": sr.get("ids", []),
                          "results": sr.get("results", []), "agent_answer": sr.get("agent_answer", ""),
                          "command": sr.get("command", ""), "t": elapsed()})
    # 찾은 문단으로 초안 → 검증 (두 단계 배지 그대로)
    try:
        d0 = time.perf_counter()
        out, calls = _split(pipeline.draft(question, passages))
        out.update({
            "qwen_calls": calls,
            "retrieval": {"name": "agent", "mode": sr.get("mode"), "ms": sr.get("ms"),
                          "ids": sr.get("ids", []), "command": sr.get("command", "")},
            "passages": passages,
            "timings": {"search_ms": sr.get("ms"), "total_ms": round((time.perf_counter() - d0) * 1000, 1)},
        })
    except Exception as e:  # noqa: BLE001
        yield _sse("error", {"stage": "draft", "detail": f"{type(e).__name__}: {e}"})
        return
    yield _sse("draft", out)
    try:
        v0 = time.perf_counter()
        draft_core = {k: out.get(k) for k in ("answer", "cited_ids", "confidence")}
        # Agent 자체 답은 검증 입력에 넣지 않는다(메인 결정 12-10) — 화면에 참고로만 보인다
        vout, vcalls = _split(pipeline.verify(question, draft_core, passages))
        vout["qwen_calls"] = vcalls
        vout["timings"] = {"total_ms": round((time.perf_counter() - v0) * 1000, 1)}
    except Exception as e:  # noqa: BLE001
        yield _sse("error", {"stage": "verify", "detail": f"{type(e).__name__}: {e}"})
        return
    yield _sse("verify", vout)
    yield _sse("done", {"t": elapsed()})


@app.get("/api/agent_stream")
def api_agent_stream(request: Request, q: str, qid: str | None = None, mode: str = "live"):
    if _is_public(request):
        msg = _sse("error", {"stage": "search", "detail": "바깥 체험 주소에서는 AutoRAG Agent 실행을 막아 두었어요. "
                             "Agent 실제 실행 장면은 시연 영상 1:30~1:51에 있어요. 기본 검색(AutoRAG lite)으로 질문해 주세요."})
        return StreamingResponse(iter([msg]), media_type="text/event-stream")
    mode = mode if mode in ("live", "cached") else "live"
    q = _clean_q(q)
    qid = re.sub(r"[^A-Z0-9]", "", (qid or "").upper())[:8] or _qid_for(q)
    return StreamingResponse(_agent_events(q, qid, mode), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main():
    import uvicorn

    import os

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8765")), log_level="info")


if __name__ == "__main__":
    main()
