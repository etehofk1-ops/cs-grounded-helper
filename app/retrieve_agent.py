"""AutoRAG Agent 검색: `autorag search` (live) 또는 미리 돌린 logs/agent_raw/<id>.json (cached).

Agent 최종 JSON의 results[].source(파일)·locations(lineStart~lineEnd) 범위 안 [XX-NN] 태그를
문단 id로 바꾼다. 정책 문서 밖 결과(웹 등)는 버린다. 절대경로는 내보내지 않고 파일 이름만 쓴다.
"""
import json
import os
import shlex
import subprocess
import time
from functools import lru_cache

from app import config, corpus
from app.corpus import TAG_RE

AGENT_HOME = os.getenv("AUTORAG_AGENT_HOME", str(config.ROOT / "autorag_home"))
AGENT_FLAGS = ["--mode", "local", "--fast-thinking", "off", "--final-thinking", "off", "--top-k", "5"]
RAW_DIR = config.Path(os.getenv("AGENT_RAW_DIR", str(config.LOGS_DIR / "agent_raw")))


def _env() -> dict:
    env = dict(os.environ)
    env.update({k: v for k, v in _dotenv().items() if v is not None})
    env["AUTORAG_HOME"] = AGENT_HOME
    env["AUTORAG_CONFIG"] = os.path.join(AGENT_HOME, "config.json")
    env["AUTORAG_NO_UPDATE_CHECK"] = "1"
    env["PATH"] = config.AUTORAG_PATH_PREFIX + os.pathsep + env.get("PATH", "")
    return env


def _dotenv() -> dict:
    from dotenv import dotenv_values

    return dict(dotenv_values(config.ROOT / ".env"))


@lru_cache(maxsize=None)
def _tag_lines(doc_name: str) -> list[tuple[int, str]]:
    """문서의 (줄 번호 1부터, 태그 id) 목록."""
    path = config.DOCS_DIR / doc_name
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        m = TAG_RE.match(line)
        if m:
            out.append((n, m.group(1)))
    return out


def ids_in_range(doc_name: str, start: int, end: int) -> list[str]:
    tags = _tag_lines(doc_name)
    ids = [t for n, t in tags if start <= n <= end]
    # 범위 시작이 문단 중간이면 그 문단도 넣는다
    before = [t for n, t in tags if n < start]
    if before:
        prev = before[-1]
        if prev not in ids and corpus.get(prev) and _covers(doc_name, prev, start):
            ids.insert(0, prev)
    return ids


def _covers(doc_name: str, pid: str, line_no: int) -> bool:
    """pid 문단이 line_no 줄까지 이어지는지(다음 태그·제목 전인지)."""
    path = config.DOCS_DIR / doc_name
    lines = path.read_text(encoding="utf-8").splitlines()
    tags = _tag_lines(doc_name)
    start = next(n for n, t in tags if t == pid)
    for n in range(start + 1, min(line_no, len(lines)) + 1):
        l = lines[n - 1]
        if TAG_RE.match(l) or l.startswith("#"):
            return False
    return True


def _clean_progress(lines: list[str]) -> list[str]:
    """스트리밍 조각(앞 줄이 다음 줄의 앞부분)은 마지막 것만 남긴다."""
    out: list[str] = []
    for t in lines:
        if out and t.startswith(out[-1]):
            out[-1] = t
        else:
            out.append(t)
    return [t for t in out if t.strip()]


def parse_stdout(stdout: str) -> tuple[dict, list[str]]:
    progress = []
    for l in stdout.splitlines():
        if l.startswith('{"type":"progress"'):
            try:
                progress.append(json.loads(l).get("text", ""))
            except json.JSONDecodeError:
                pass
    i = stdout.rfind("\n{\n")
    body = stdout[i + 1:] if i >= 0 else stdout[stdout.find("{"):]
    return json.loads(body), _clean_progress(progress)


def convert(final: dict) -> tuple[list[str], list[dict]]:
    """최종 JSON → (문단 id 목록, 결과 요약 목록). 정책 문서 밖 결과는 버린다."""
    ids: list[str] = []
    results = []
    for r in final.get("results", []) or []:
        name = os.path.basename(str(r.get("source", "")))
        if not (config.DOCS_DIR / name).exists():
            continue
        r_ids: list[str] = []
        locs = []
        for loc in r.get("locations", []) or []:
            s, e = loc.get("lineStart"), loc.get("lineEnd")
            if s is None:
                continue
            e = e if e is not None else s
            locs.append([s, e])
            for pid in ids_in_range(name, int(s), int(e)):
                if pid not in r_ids:
                    r_ids.append(pid)
        for pid in r_ids:
            if pid not in ids:
                ids.append(pid)
        results.append({"number": r.get("number"), "source": name, "title": r.get("title"),
                        "summary": r.get("summary"), "lines": locs, "ids": r_ids})
    return ids, results


def _package(final: dict, progress: list[str], ms: float, command: str, mode: str) -> dict:
    ids, results = convert(final)
    return {
        "retriever": "agent",
        "mode": mode,
        "ids": ids,
        "results": results,
        "agent_answer": str(final.get("answer", "") or ""),
        "progress": progress,
        "passages": [p for p in (corpus.get(i) for i in ids) if p],
        "ms": ms,
        "command": command,
    }


def live_command(query: str) -> str:
    """화면에 보일 명령 줄(키 없음)."""
    return "autorag " + " ".join(shlex.quote(a) for a in ["search", query, "--json", *AGENT_FLAGS])


def _run_streaming(args: list[str], timeout: int, on_progress) -> tuple[int, str, str]:
    """stdout 을 줄마다 읽으며 progress 줄을 on_progress(text, raw_line)로 넘긴다.
    on_progress 가 예외를 내면 프로세스를 끝내고 그 예외를 다시 낸다."""
    import threading

    proc = subprocess.Popen([config.AUTORAG_BIN, *args], env=_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1)
    err_chunks: list[str] = []
    drain = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
    drain.start()
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    out_lines: list[str] = []
    try:
        for line in proc.stdout:
            out_lines.append(line)
            if line.startswith('{"type":"progress"'):
                try:
                    text = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue
                on_progress(text, line.rstrip("\n"))
        proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        timer.cancel()
    drain.join(timeout=2)
    return proc.returncode, "".join(out_lines), "".join(err_chunks)


def retrieve_live(query: str, timeout: int = 600, on_progress=None) -> dict:
    """on_progress(text, raw_line) 를 주면 진행 줄을 실시간으로 넘긴다(명령·플래그·환경은 같음)."""
    args = ["search", query, "--json", *AGENT_FLAGS]
    shown = "autorag " + " ".join(shlex.quote(a) for a in args)
    t0 = time.perf_counter()
    if on_progress is None:
        proc = subprocess.run([config.AUTORAG_BIN, *args], env=_env(), capture_output=True, text=True, timeout=timeout)
        code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    else:
        code, stdout, stderr = _run_streaming(args, timeout, on_progress)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    try:
        final, progress = parse_stdout(stdout)
    except (json.JSONDecodeError, ValueError):
        raise RuntimeError(f"autorag search 실패(code {code}): {stderr[-300:]}")
    return _package(final, progress, ms, shown, "live")


def retrieve_cached(qid: str) -> dict:
    path = RAW_DIR / f"{qid}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    final = raw.get("final") or {}
    if not final.get("results") and final.get("ok") is False:
        raise RuntimeError(f"agent_raw/{qid} 실패 기록: {str(final)[:200]}")
    flags = raw.get("flags") or AGENT_FLAGS
    shown = f"(cached logs/agent_raw/{qid}.json) autorag search <질문> --json " + " ".join(flags)
    return _package(final, [], raw.get("ms"), shown, "cached")


def has_cached(qid: str) -> bool:
    return (RAW_DIR / f"{qid}.json").exists()


def retrieve(query: str, qid: str | None = None, mode: str = "auto", on_progress=None) -> dict:
    """mode: live | cached | auto(qid 캐시가 있으면 cached, 없으면 live)."""
    if mode == "cached" or (mode == "auto" and qid and has_cached(qid)):
        if not qid:
            raise ValueError("cached 모드에는 qid가 필요")
        return retrieve_cached(qid)
    return retrieve_live(query, on_progress=on_progress)
