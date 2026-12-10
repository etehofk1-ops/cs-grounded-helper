"""여러 번 돌린 실행 결과를 검색 방식별로 모아 logs/compare.json을 만든다.

같은 60문항을 방식마다 여러 번 돌리면 모델 응답이 조금씩 흔들린다(temperature=0이어도).
그래서 한 번의 숫자 대신 회차를 모두 합친 비율과, 회차별 최저~최고를 함께 남긴다.

사용: python -m eval.build_compare --since 20261210_131200
  --since 이후 시각의 logs/run_<retriever>_<ts>.jsonl만 모은다(프롬프트를 바꾼 뒤의 실행만 비교하려고).
  채점 파일(logs/score_*.json)이 없으면 eval.score를 먼저 돌린다.
"""
import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"

LABELS = {
    "basic": "기본 검색 (BM25)",
    "autorag": "AutoRAG (lite 검색)",
    "agent": "AutoRAG Agent (search)",
    "hybrid": "AutoRAG lite 초안 + Agent 근거 더해 검증",
    "autorag-flashverify": "(비교) AutoRAG lite, 검증도 qwen3.8-flash",
}
METRICS = {"acc": "①", "cite": "②", "handoff": "③", "over": "④"}
FRAC = re.compile(r"(\d+)\s*/\s*(\d+)")


def runs_for(retriever: str, since: str) -> list[Path]:
    out = []
    for p in sorted(LOGS.glob(f"run_{retriever}_*.jsonl")):
        ts = p.stem.split("_", 2)[2]
        if ts >= since:
            out.append(p)
    return out


def score_of(run: Path) -> dict:
    sj = LOGS / run.name.replace("run_", "score_").replace(".jsonl", ".json")
    if not sj.exists():
        subprocess.run([sys.executable, "-m", "eval.score", str(run)], cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL)
    return json.loads(sj.read_text(encoding="utf-8"))


def frac(s: str) -> tuple[int, int]:
    m = FRAC.search(s or "")
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def build_row(retriever: str, runs: list[Path]) -> dict | None:
    if not runs:
        return None
    scores = [score_of(r) for r in runs]
    row = {"key": retriever, "label": LABELS.get(retriever, retriever), "n_runs": len(runs),
           "logs": [f"logs/{r.name}" for r in runs]}
    for key, sym in METRICS.items():
        nums = [frac(s["summary"].get(sym, "")) for s in scores]
        a, b = sum(n for n, _ in nums), sum(d for _, d in nums)
        per = [n / d for n, d in nums if d]
        row[key] = f"{a}/{b}"
        row[f"{key}_p"] = round(a / b, 4) if b else None
        row[f"{key}_range"] = [round(min(per), 4), round(max(per), 4)] if per else None
    ms = [float(s["summary"].get("평균 ms", 0) or 0) for s in scores]
    row["ms"] = round(sum(ms) / len(ms)) if ms else None
    row["log"] = row["logs"][-1]
    if retriever in ("agent", "hybrid"):
        # cached 실행의 평균 ms에는 Agent 검색 시간이 빠져 있다. 원본 실행(logs/agent_raw)의 시간을 따로 더한다.
        raw = [json.loads(f.read_text(encoding="utf-8")).get("ms", 0) for f in (LOGS / "agent_raw").glob("*.json")]
        if raw:
            row["search_ms"] = round(sum(raw) / len(raw))
            row["ms_total"] = row["ms"] + row["search_ms"]
            row["search_note"] = f"Agent 검색 {len(raw)}문항 원본 실행 평균(3~6개 동시 실행)"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="00000000_000000", help="이 시각(YYYYMMDD_HHMMSS) 이후 실행만")
    ap.add_argument("--retrievers", default="basic,autorag,agent")
    a = ap.parse_args()
    rows = []
    for r in a.retrievers.split(","):
        row = build_row(r, runs_for(r, a.since))
        if row:
            rows.append(row)
    out = {"generated_at": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"), "n": 60,
           "note": "회차를 모두 합친 비율. *_range는 회차별 최저~최고. ①②는 넘기지 않은 답만, ④는 답할 수 있는 45문항 중 넘긴 비율.",
           "since": a.since, "rows": rows}
    (LOGS / "compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for row in rows:
        print(row["label"], row["n_runs"], "회 |",
              " ".join(f"{METRICS[k]} {row[k]} ({row[k + '_p']:.0%}, {row[k + '_range'][0]:.0%}~{row[k + '_range'][1]:.0%})"
                       for k in METRICS if row[k + "_p"] is not None), "|", row["ms"], "ms")
    print("→ logs/compare.json")


if __name__ == "__main__":
    main()
