"""'기본 RAG'(검색 → 한 번 답)와 비교하는 표, 문서끼리 어긋나는 조건 문항만 따로 본 표를 만든다.

- 기본 RAG: eval.draft_only로 만든 사본(같은 검색 결과로 빠른 모델이 한 번에 답, 검증·우선순위·넘김 없음).
  넘김 칸이 없으므로 ③은 두 가지로 센다. 넘김 표시(항상 0)와, 답 문장이 사람 확인을 안내한 것까지 넘김으로 쳐 준 값.
- 우리: 같은 실행의 최종 답(안전장치 켬 사본, *-guard).
- ①은 Qwen 판정(eval.score). 조건 문항 ①은 GPT 재판정(logs/judge_gpt_60.csv)으로도 센다.

    python -m eval.baseline_table  → logs/compare_chatbot.json
"""
import csv
import hashlib
import json
from pathlib import Path

from app.pipeline import HANDOFF_PAT

L = Path(__file__).resolve().parent.parent / "logs"
STAMPS = {  # compare.json과 같은 회차(--since 20261210_131200)
    "basic": ["131217", "131800", "132228"],
    "basic20": ["134204", "134407", "134615"],
    "autorag": ["131449", "132010", "132421"],
    "agent": ["132450", "132649", "132852"],
    "hybrid": ["133610", "133841", "134106"],
}
GPT = {r["key"]: r["verdict"] for r in csv.DictReader(open(L / "judge_gpt_60.csv", encoding="utf-8"))}


def items(key, stamps):
    out = []
    for s in stamps:
        f = L / f"score_{key}_20261210_{s}.json"
        if f.exists():
            out += [i for i in json.loads(f.read_text(encoding="utf-8"))["items"] if "error" not in i]
    return out


def rate(n, d):
    return {"p": round(n / d, 4) if d else None, "n": n, "d": d}


def summary(it, text_handoff=False):
    kept = [i for i in it if i["type"] in "AC" and not i["handoff"]]
    cond = [i for i in kept if i["type"] == "C"]
    h = [i for i in it if i["type"] == "H"]
    ac = [i for i in it if i["type"] in "AC"]
    res = {
        "①": rate(sum(i["correct"] for i in kept), len(kept)),
        "①조건": rate(sum(i["correct"] for i in cond), len(cond)),
        "②": rate(sum(bool(i.get("cite_first")) for i in kept), len(kept)),
        "③": rate(sum(i["handoff"] for i in h), len(h)),
        "④": rate(sum(i["handoff"] for i in ac), len(ac)),
    }
    if text_handoff:
        res["③_답문장안내포함"] = rate(sum(bool(HANDOFF_PAT.search(i["answer"])) for i in h), len(h))
        res["④_답문장안내포함"] = rate(sum(bool(HANDOFF_PAT.search(i["answer"])) for i in ac), len(ac))
    return res


def gpt_cond(it):
    a = b = 0
    for i in it:
        if i["type"] != "C" or i["handoff"]:
            continue
        if i["judge_by"] == "llm":
            k = hashlib.sha1("\x1f".join([i["question"], i["gold"], i["answer"]]).encode()).hexdigest()[:10]
            if k not in GPT:
                continue
            ok = GPT[k] == "예"
        else:
            ok = bool(i["correct"])
        a += ok
        b += 1
    return rate(a, b)


def main():
    out = {"note": "60문항 × 3회. 기본 RAG = 같은 검색으로 빠른 모델이 한 번에 답(검증·우선순위·넘김 없음). ①은 Qwen 판정, ①조건_GPT는 GPT 재판정.",
           "chatbot": {}, "ours": {}, "cond_gpt": {}}
    for r in ["basic", "autorag", "agent"]:
        out["chatbot"][r] = summary(items(f"{r}-draftonly", STAMPS[r]), text_handoff=True)
    for r in STAMPS:
        out["ours"][r] = summary(items(f"{r}-guard", STAMPS[r]))
        out["cond_gpt"][r] = gpt_cond(items(r, STAMPS[r]))
    (L / "compare_chatbot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ["chatbot", "ours"]:
        for r, v in out[k].items():
            print(k, r, {m: f"{100*x['p']:.0f}%" if x["p"] is not None else "-" for m, x in v.items()})
    print("cond_gpt", {r: f"{100*v['p']:.0f}% ({v['n']}/{v['d']})" for r, v in out["cond_gpt"].items()})


if __name__ == "__main__":
    main()
