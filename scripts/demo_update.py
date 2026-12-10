"""문서 갱신 시연을 명령줄에서 돌린다(화면의 「판단을 문서에 추가」·「처음 상태로」와 같은 흐름).

  .venv/bin/python scripts/demo_update.py setup        # demo_live/ 만들기 + 첫 색인
  .venv/bin/python scripts/demo_update.py ask [-n 3]   # H01 을 AutoRAG lite 로 묻기(넘김 여부·인용 id·시간)
  .venv/bin/python scripts/demo_update.py add          # PD-09 덧붙이고 색인 새로 고침
  .venv/bin/python scripts/demo_update.py reset        # 처음 문서로 되돌리고 색인 새로 고침

평가 정본(data/policy_docs)과 평가용 lite 홈은 건드리지 않는다(DEMO_LIVE=1 로 demo_live/ 만 씀).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["DEMO_LIVE"] = "1"   # app.config 를 부르기 전에 — 문서·lite 홈을 demo_live/ 로
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import demo_live  # noqa: E402


def _ask(n: int, question: str, out: str | None) -> None:
    from app import pipeline  # noqa: WPS433

    state = "추가 뒤" if demo_live.rule_added() else "추가 전"
    rows = []
    for i in range(1, n + 1):
        t0 = time.perf_counter()
        r = pipeline.answer(question, "autorag")
        ms = round((time.perf_counter() - t0) * 1000)
        row = {"state": state, "run": i, "handoff": r["handoff"], "cited_ids": r["cited_ids"],
               "search_ids": r["search"].get("ids", []), "ms": r["ms"], "wall_ms": ms,
               "answer": r["answer"], "handoff_reason": r["final"].get("handoff_reason", "")}
        rows.append(row)
        print(f'[{state} {i}/{n}] {"상담원 연결" if row["handoff"] else "바로 답"} · 인용 {",".join(row["cited_ids"]) or "-"}'
              f' · 검색 {row["ms"]["search"]}ms 초안 {row["ms"]["draft"]}ms 검증 {row["ms"]["verify"]}ms 합계 {row["ms"]["total"]}ms')
        print(f'    답: {row["answer"]}')
        if row["handoff"]:
            print(f'    넘긴 이유: {row["handoff_reason"]}')
    if out:
        with open(out, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="문서 갱신 시연(demo_live/)")
    ap.add_argument("cmd", choices=["setup", "add", "reset", "ask", "status"])
    ap.add_argument("-n", type=int, default=1, help="ask 반복 횟수")
    ap.add_argument("-q", "--question", default=demo_live.QUESTION)
    ap.add_argument("--out", help="ask 결과를 JSON 줄로 덧붙일 파일")
    ap.add_argument("--force", action="store_true", help="setup: 이미 있어도 다시 복사")
    a = ap.parse_args()

    if a.cmd == "setup":
        r = demo_live.setup(force=a.force)
        print(("만듦" if r.get("created") else "이미 있음") + (f' · 색인 {r["refresh_ms"]}ms' if r.get("refresh_ms") else ""))
    elif a.cmd == "add":
        r = demo_live.add_rule()
        print(f'{r["rule_id"]} {"덧붙임" if r["added"] else "이미 있음"} · $ {r["command"]} · 색인 새로 고침 {r["refresh_ms"]}ms')
    elif a.cmd == "reset":
        r = demo_live.reset()
        print(f'처음 상태로 · 바뀐 파일 {r.get("changed") or "-"} · 색인 새로 고침 {r.get("refresh_ms")}ms')
    elif a.cmd == "status":
        print(json.dumps(demo_live.status(), ensure_ascii=False, indent=1))
    else:
        if not demo_live.is_ready():
            demo_live.setup()
        _ask(a.n, a.question, a.out)


if __name__ == "__main__":
    main()
