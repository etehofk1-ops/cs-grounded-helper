"""AutoRAG 검색: AutoRAG CLI(lite retrieve)를 subprocess로 부른다.

결과는 문단 묶음이므로 안의 [XX-NN] 태그를 순서대로 뽑아 문단 id 목록으로 바꾼다.
"""
import json
import os
import shlex
import subprocess
import time

from app import config, corpus
from app.corpus import ID_RE


def _env() -> dict:
    env = dict(os.environ)
    env["AUTORAG_HOME"] = config.AUTORAG_HOME_DIR
    env["AUTORAG_CONFIG"] = os.path.join(config.AUTORAG_HOME_DIR, "config.json")
    env["PATH"] = config.AUTORAG_PATH_PREFIX + os.pathsep + env.get("PATH", "")
    return env


def _run(args: list[str], timeout: int = 60) -> tuple[dict, float, str]:
    cmd = [config.AUTORAG_BIN, *args]
    shown = "autorag " + " ".join(shlex.quote(a) for a in args)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=_env(), capture_output=True, text=True, timeout=timeout)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    out = proc.stdout.strip()
    start = out.find("{")
    if proc.returncode != 0 or start < 0:
        raise RuntimeError(f"autorag 실패(code {proc.returncode}): {(proc.stderr or out)[-400:]}")
    return json.loads(out[start:]), ms, shown


def retrieve(query: str, mode: str = "lite", top_k: int = 5) -> dict:
    if mode != "lite":
        raise NotImplementedError(f"mode={mode} 는 아직 없음")
    data, ms, shown = _run(["lite", "retrieve", query, "--top-k", str(top_k), "--json"])
    if not data.get("ok", False):
        raise RuntimeError(f"autorag ok=false: {str(data)[:300]}")
    ids: list[str] = []
    chunks = []
    for r in data.get("results", []):
        content = r.get("content", "")
        chunk_ids = list(dict.fromkeys(ID_RE.findall(content)))
        for pid in chunk_ids:
            if pid not in ids:
                ids.append(pid)
        md = r.get("metadata", {}) or {}
        chunks.append({
            "number": r.get("number"),
            "source": os.path.basename(r.get("source", "")),
            "method": r.get("method"),
            "score": r.get("score"),
            "lines": [md.get("lineNumber"), md.get("lineEnd")],
            "ids": chunk_ids,
            "content": content,
        })
    passages = [p for p in (corpus.get(i) for i in ids) if p]
    return {
        "retriever": "autorag",
        "mode": mode,
        "ids": ids,
        "chunks": chunks,
        "passages": passages,
        "ms": ms,
        "command": shown,
    }
