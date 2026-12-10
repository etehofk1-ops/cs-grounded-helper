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
    "basic20": "(공정 비교) 기본 검색, 문단 20개",
    "hybrid": "AutoRAG lite 초안 + Agent 근거 더해 검증",
    "autorag-flashverify": "(비교) AutoRAG lite, 검증도 qwen3.8-flash",
    "autorag-flashverify-guard": "(비교) AutoRAG lite, 검증도 qwen3.8-flash + 넘김 안전장치",
    "basic-guard": "기본 검색 + 넘김 안전장치",
    "autorag-guard": "AutoRAG lite + 넘김 안전장치",
    "agent-guard": "AutoRAG Agent + 넘김 안전장치",
    "hybrid-guard": "lite 초안 + Agent 근거 검증 + 넘김 안전장치",
    "basic20-guard": "기본 검색 문단 20개 + 넘김 안전장치",
}
def label_of(key: str) -> str:
    """'agent-holdout-guard' 같은 새 문항 이름은 'agent-guard' 라벨에 (새 문항)을 붙인다."""
    if "-holdout" in key:
        base = key.replace("-holdout", "")
        return LABELS.get(base, base) + " (새 문항)"
    return LABELS.get(key, key)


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
    row = {"key": retriever, "label": label_of(retriever), "n_runs": len(runs),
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
    # 공정 비교: 검증 단계에 들어간 근거 문단 수(검색마다 다르다)
    counts = []
    by_type = {}
    for r in runs:
        for line in r.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            n_ids = len(rec.get("retrieved_ids") or [])
            counts.append(n_ids)
            by_type.setdefault(rec.get("type") or "?", []).append(n_ids)
    if counts:
        row["passages_avg"] = round(sum(counts) / len(counts), 1)
        row["passages_max"] = max(counts)
        # 문항 유형(답함·조건·넘김)별 평균 문단 수
        row["passages_avg_by_type"] = {t: round(sum(v) / len(v), 1) for t, v in sorted(by_type.items())}
    if retriever in ("agent", "hybrid"):
        # cached 실행의 평균 ms에는 Agent 검색 시간이 빠져 있다. 원본 실행(logs/agent_raw)의 시간을 따로 더한다.
        # 이 실행에 든 문항의 원본 실행만(다른 문항 세트의 agent_raw가 섞이지 않게, Codex 검토 12-10)
        ids = {json.loads(l)["id"] for l in runs[-1].read_text(encoding="utf-8").splitlines() if l.strip()}
        raw = [json.loads(f.read_text(encoding="utf-8")).get("ms", 0) for f in (LOGS / "agent_raw").glob("*.json")
               if f.stem in ids]
        if raw:
            row["search_ms"] = round(sum(raw) / len(raw))
            row["ms_total"] = row["ms"] + row["search_ms"]
            row["search_note"] = f"Agent 검색 {len(raw)}문항 원본 실행 평균(3~6개 동시 실행)"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="00000000_000000", help="이 시각(YYYYMMDD_HHMMSS) 이후 실행만")
    ap.add_argument("--retrievers", default="basic,autorag,agent,hybrid")
    ap.add_argument("--out", default="compare.json", help="logs/ 아래 출력 파일 이름(새 문항 비교는 compare_holdout.json)")
    a = ap.parse_args()
    rows = []
    for r in a.retrievers.split(","):
        row = build_row(r, runs_for(r, a.since))
        if row:
            rows.append(row)
    from eval.common import load_questions
    out = {"generated_at": dt.datetime.now().strftime("%Y-%m-%dT%H:%M"), "n": len(load_questions()),
           "note": "회차를 모두 합친 비율. *_range는 회차별 최저~최고. ①②는 넘기지 않은 답만, ④는 답할 수 있는 문항 중 넘긴 비율.",
           "since": a.since, "rows": rows}
    (LOGS / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for row in rows:
        print(row["label"], row["n_runs"], "회 |",
              " ".join(f"{METRICS[k]} {row[k]} ({row[k + '_p']:.0%}, {row[k + '_range'][0]:.0%}~{row[k + '_range'][1]:.0%})"
                       for k in METRICS if row[k + "_p"] is not None), "|", row["ms"], "ms")
    print(f"→ logs/{a.out}")


if __name__ == "__main__":
    main()
