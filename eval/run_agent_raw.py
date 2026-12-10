"""AutoRAG Agent(`autorag search`)를 60문항에 그대로 돌려 원본 출력을 모은다.
결과는 logs/agent_raw/<id>.json (마지막 최종 JSON) + .progress (진행 줄) + 걸린 시간.
나중에 app 쪽 검증 단계가 이 결과의 근거 위치를 문단 id로 바꿔 쓴다."""
import csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import config  # noqa: E402  (.env의 AUTORAG_BIN·AUTORAG_PATH_PREFIX를 읽음)
OUT = ROOT / "logs" / "agent_raw"


def env():
    e = dict(os.environ)
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            e[k.strip()] = v.strip()
    e["PATH"] = config.AUTORAG_PATH_PREFIX + os.pathsep + e["PATH"]
    e["AUTORAG_HOME"] = str(ROOT / "autorag_home")
    e["AUTORAG_CONFIG"] = str(ROOT / "autorag_home" / "config.json")
    e["AUTORAG_NO_UPDATE_CHECK"] = "1"
    return e


def run_one(row, flags):
    qid = row["id"]
    dst = OUT / f"{qid}.json"
    if dst.exists():
        return qid, "skip"
    t = time.time()
    p = subprocess.run([config.AUTORAG_BIN, "search", row["질문"], "--json", *flags],
                       capture_output=True, text=True, env=env(), timeout=600)
    ms = int((time.time() - t) * 1000)
    s = p.stdout
    i = s.rfind("\n{\n")
    try:
        final = json.loads(s[i + 1:] if i >= 0 else s)
    except Exception:
        final = {"ok": False, "error": "parse", "stderr_tail": p.stderr[-400:]}
    progress = [l for l in s.splitlines() if l.startswith('{"type":"progress"')]
    dst.write_text(json.dumps({"id": qid, "question": row["질문"], "exit": p.returncode, "ms": ms,
                               "flags": flags, "progress_lines": len(progress), "final": final},
                              ensure_ascii=False, indent=1))
    return qid, f"exit={p.returncode} {ms}ms"


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    flags = sys.argv[2:] or ["--mode", "local", "--fast-thinking", "off", "--final-thinking", "off", "--top-k", "5"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "data" / "test_questions.csv", encoding="utf-8")))
    with ThreadPoolExecutor(workers) as ex:
        for qid, st in ex.map(lambda r: run_one(r, flags), rows):
            print(time.strftime("%H:%M:%S"), qid, st, flush=True)
