"""'일반 RAG 챗봇' 기준선: 같은 검색 결과로 빠른 모델이 한 번에 낸 초안을 그대로 최종 답으로 본 사본을 만든다.

초안 지시문(DRAFT_SYSTEM)에는 우선순위 규칙도 넘김 기준도 없다. 검색 → 한 번 답하는 흔한 RAG 챗봇과 같다.
새 API 호출 없이, 이미 돌린 실행 로그의 draft만 꺼낸다. 넘김 칸이 없으므로 handoff는 항상 False.

    python -m eval.draft_only logs/run_basic_<stamp>.jsonl ...
    → logs/run_<검색>-draftonly_<stamp>.jsonl
"""
import json
import sys
from pathlib import Path


def convert(path: Path) -> Path:
    name, stamp = path.stem[len("run_"):].rsplit("_", 2)[0], "_".join(path.stem.rsplit("_", 2)[1:])
    out = path.with_name(f"run_{name}-draftonly_{stamp}.jsonl")
    lines = []
    for l in path.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if "error" not in r:
            d = r.get("draft") or {}
            r["answer"] = d.get("answer", "")
            r["cited_ids"] = d.get("cited_ids", [])
            r["handoff"] = False
            r["note"] = "draft-only baseline: 검증·우선순위·넘김 없이 초안을 최종 답으로 봄"
        lines.append(json.dumps(r, ensure_ascii=False))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(convert(Path(p)))
