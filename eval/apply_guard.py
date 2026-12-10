"""실행 로그에 넘김 안전장치(app.pipeline.handoff_guard)를 사후 적용한 사본을 만든다.
python -m eval.apply_guard logs/run_<검색>_<시각>.jsonl ...  → logs/run_<검색>-guard_<시각>.jsonl
검증까지의 Qwen 호출은 그대로 두고 표시만 맞추므로, 같은 실행에서 켠 것과 끈 것을 바로 비교할 수 있다."""
import json
import sys
from pathlib import Path

from app.pipeline import handoff_guard


def main():
    for arg in sys.argv[1:]:
        src = Path(arg)
        name, stamp = src.stem[len("run_"):].rsplit("_", 2)[0], "_".join(src.stem.rsplit("_", 2)[1:])
        dst = src.with_name(f"run_{name}-guard_{stamp}.jsonl")
        n = 0
        with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
            for line in fi:
                r = json.loads(line)
                fin = handoff_guard(r.get("final") or {})
                if fin.get("guarded"):
                    n += 1
                    r["final"] = fin
                    r["handoff"] = True
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{dst.name}: {n}문항 넘김으로 바뀜")


if __name__ == "__main__":
    main()
