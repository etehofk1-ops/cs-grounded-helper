"""60문항 실행: python -m eval.run_eval --retriever basic|autorag [--limit N] [--ids A01,C04]"""
import argparse
import datetime
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from app import config, pipeline, retrieve_agent
from eval.common import load_questions


def run_one(q: dict, retriever: str, agent_live: bool = False) -> dict:
    row = {"id": q["id"], "type": q["유형"], "question": q["질문"], "retriever": retriever}
    try:
        if retriever == "agent" and not agent_live and not retrieve_agent.has_cached(q["id"]):
            raise FileNotFoundError(f"agent 캐시 없음: {retrieve_agent.RAW_DIR.name}/{q['id']}.json (--agent-live 로 직접 호출 가능)")
        r = pipeline.answer(q["질문"], retriever, qid=q["id"])
        calls = r["qwen_calls"]
        row.update({
            "retrieved_ids": r["search"]["ids"],
            "search_command": r["search"].get("command"),
            "search_mode": r["search"].get("mode"),
            "agent_answer": r["search"].get("agent_answer"),
            "draft": r["draft"],
            "final": r["final"],
            "answer": r["answer"],
            "cited_ids": r["cited_ids"],
            "handoff": r["handoff"],
            "ms": r["ms"],
            "qwen_calls": calls,
            "n_calls": len(calls),
            "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
        })
    except Exception as e:  # 실패 문항은 남기고 계속
        row["error"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()[-1500:]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", choices=list(pipeline.RETRIEVERS), required=True)
    ap.add_argument("--tag", default="", help="로그 이름 꼬리표(예: flashverify, holdout) → run_<retriever>-<tag>_<시각>.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="쉼표 구분 문항 id")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--agent-live", action="store_true", help="agent 캐시가 없으면 autorag search 를 직접 부름(문항당 약 2분)")
    args = ap.parse_args()

    qs = load_questions()
    if args.ids:
        want = [x.strip() for x in args.ids.split(",") if x.strip()]
        qs = [q for q in qs if q["id"] in want]
    if args.limit:
        qs = qs[: args.limit]

    config.LOGS_DIR.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{args.retriever}-{args.tag}" if args.tag else args.retriever
    out_path = config.LOGS_DIR / f"run_{name}_{stamp}.jsonl"
    lock = threading.Lock()
    print(f"{len(qs)}문항, retriever={args.retriever}, today={config.today()}, models={config.describe()['fast_model']}/{config.describe()['model']} → {out_path}")
    t0 = time.perf_counter()
    rows = {}
    with ThreadPoolExecutor(max_workers=min(4, args.workers)) as ex, open(out_path, "w", encoding="utf-8") as f:
        futs = {ex.submit(run_one, q, args.retriever, args.agent_live): q["id"] for q in qs}
        for fut in as_completed(futs):
            row = fut.result()
            rows[row["id"]] = row
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            if "error" in row:
                print(f"  {row['id']} ERROR {row['error'][:200]}")
            else:
                print(f"  {row['id']} handoff={row['handoff']} cited={row['cited_ids']} ms={row['ms']['total']:.0f} | {row['answer'][:80]}")
    errs = sum(1 for r in rows.values() if "error" in r)
    print(f"끝: {len(rows)}문항, 오류 {errs}, {time.perf_counter() - t0:.1f}s → {out_path}")


if __name__ == "__main__":
    main()
