"""채점: python -m eval.score logs/run_<...>.jsonl   (docs/scoring.md 를 따른다)

① 정답률: 넘기지 않은 A+C 중 정답요지 핵심값이 답에 있고 틀린 값이 없음
   규칙 판정 먼저(금액·숫자·가능/불가), 애매하면 Qwen 판정(예/아니오/부분, 부분=틀림)
② 근거 일치율: 넘기지 않은 A+C 중 cited_ids 에 정답 첫 근거id 포함 (보조: 모든 id 포함)
③ H 중 handoff=true
④ A+C 중 handoff=true
보조: 검색 적중률(검색 결과 안에 정답 첫 id), 평균 시간
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import config, qwen
from eval.common import load_questions

TYPE_CODE = {"답함": "A", "조건": "C", "넘김": "H"}

NEG_GOLD = re.compile(r"^(안 된다|안 붙는다|받지 않|할 수 없|불가|없다|하지 않|주지 않)")
POS_GOLD = re.compile(r"^(가능하다|된다|있다)")
NEG_ANS = re.compile(r"(불가|안 됩|안 돼|되지 않|받지 않|할 수 없|하실 수 없|수 없습니다|드리지 않|하지 않습니다|않습니다)")
POS_ANS = re.compile(r"(가능합니다|가능해요|가능하며|가능하고|할 수 있|하실 수 있|됩니다)")
# "아니요, 쿠폰은 하나만 쓸 수 있습니다"처럼 부정 대답 + 제한 표현이 섞이면 가능/불가를 규칙으로 정하지 않고 의미 판정으로 보낸다
# (Codex 독립 검토 12-10: A20 맞는 답을 9회 모두 '가능/불가 반대'로 틀리게 채점하던 버그)
NEG_LEAD = re.compile(r"^\s*(아니요|아니오|아뇨)")
RESTRICT = re.compile(r"(하나|한 개|한 장|한 번|1회|1개|1장)만")

_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(만|천)?\s*(원|일|%|cm|시|영업일|벌)?")


def numbers(text: str) -> dict[str, set[str]]:
    """텍스트 안 숫자를 단위별로 정규화해 모은다. 'N만 원'·'N천 원'은 원 단위로 바꾼다."""
    out: dict[str, set[str]] = {}
    text = re.sub(r"(\d{4})-(\d{2})-(\d{2})", lambda m: f"{int(m.group(2))}월 {int(m.group(3))}일", text)
    text = re.sub(r"(\d{1,2})-(\d{1,2})(?!\d)", lambda m: f"{int(m.group(1))}월 {int(m.group(2))}일", text)
    for m in _NUM_RE.finditer(text):
        raw, mult, unit = m.group(1).replace(",", ""), m.group(2), m.group(3) or ""
        try:
            val = float(raw)
        except ValueError:
            continue
        if mult == "만":
            val *= 10000
            unit = unit or "원"
        elif mult == "천":
            val *= 1000
            unit = unit or "원"
        v = str(int(val)) if val == int(val) else str(val)
        out.setdefault(unit, set()).add(v)
    return out


def key_values(gold: str) -> dict[str, set[str]]:
    """정답요지 첫 문장의 금액·%·cm·일 값(괄호 안 보충 설명은 뺀다)."""
    first = re.split(r"(?<=다)\.\s*", gold.strip())[0]
    first = re.sub(r"\([^)]*\)", "", first)
    nums = numbers(first)
    return {u: v for u, v in nums.items() if u in ("원", "%", "cm", "일", "시", "영업일")}


def polarity_gold(gold: str):
    g = gold.strip()
    if NEG_GOLD.match(g):
        return "neg"
    if POS_GOLD.match(g):
        return "pos"
    return None


def polarity_ans(ans: str):
    # 첫 문장 기준으로 본다(뒤 문장의 '단, ~은 안 됩니다' 같은 보충에 흔들리지 않게)
    first = re.split(r"(?<=[.!?。])\s+", ans.strip())[0]
    neg, pos = bool(NEG_ANS.search(first)), bool(POS_ANS.search(first))
    if NEG_LEAD.search(first):
        neg = True
    if RESTRICT.search(first):
        return None
    if neg and not pos:
        return "neg"
    if pos and not neg:
        return "pos"
    return None


def rule_judge(gold: str, ans: str) -> tuple[str, str]:
    """('correct'|'wrong'|'unsure', 이유)"""
    keys = key_values(gold)
    pol = polarity_gold(gold)
    got = numbers(ans)
    missing = [f"{v}{u}" for u, vs in keys.items() for v in vs if v not in got.get(u, set())]
    ap = polarity_ans(ans)
    if pol and ap and pol != ap:
        return "wrong", f"가능/불가 반대(정답 {pol}, 답 {ap})"
    if not keys and not pol:
        return "unsure", "핵심값 없음"
    if missing:
        return "unsure", f"핵심값 빠짐: {missing}"
    if pol and ap is None:
        return "unsure", "가능/불가 표현을 못 찾음"
    gold_all = numbers(gold)
    extra = sorted(got.get("원", set()) - gold_all.get("원", set()))
    if extra:
        return "unsure", f"정답요지에 없는 금액: {extra}"
    return "correct", f"핵심값 {dict((u, sorted(v)) for u, v in keys.items())} 있음, 가능/불가 {pol or '-'}"


LLM_SYSTEM = """너는 고객센터 답변 채점자다. [정답요지]와 [답변]이 같은 뜻인지 판정한다.
- 정답요지의 핵심값(금액·기간·가능/불가·조건)이 답변에 모두 맞게 있으면 "예".
- 핵심값이 틀리거나 반대면 "아니오".
- 일부만 맞거나 중요한 조건이 빠지면 "부분".
- 답변에 덧붙인 말이 정답요지와 어긋나지 않으면 문제 삼지 않는다.
출력은 JSON 하나: {"verdict": "예"|"아니오"|"부분", "reason": "한 문장"}"""


def llm_judge(question: str, gold: str, ans: str) -> tuple[str, str, dict]:
    user = f"[질문]\n{question}\n\n[정답요지]\n{gold}\n\n[답변]\n{ans}"
    data, rec = qwen.chat_json(LLM_SYSTEM, user, config.QWEN_MODEL, "score", thinking=False)
    v = str(data.get("verdict", "")).strip()
    return v, str(data.get("reason", "")), rec


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


# 같은 실행 기록의 같은 (질문, 정답요지, 답)은 그때 받은 Qwen 판정을 다시 쓴다.
# 채점기 규칙을 고쳐 다시 채점할 때, 규칙 수정 말고 판정 모델의 흔들림이 숫자를 바꾸지 않게 하려는 것(회차 사이에는 공유하지 않음)
JUDGE_CACHE_PATH = Path(__file__).resolve().parent.parent / "logs" / "judge_cache.json"
try:
    JUDGE_CACHE = json.loads(JUDGE_CACHE_PATH.read_text(encoding="utf-8"))
except Exception:
    JUDGE_CACHE = {}


def score(path: Path):
    qs = {q["id"]: q for q in load_questions()}
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # 정답지에서 뺀 문항(예: 새 문항 중 정답이 애매해 제외한 X10)은 채점하지 않는다
    rows = [r for r in rows if r["id"] in qs]
    rows.sort(key=lambda r: r["id"])

    def judge(r):
        q = qs[r["id"]]
        t = TYPE_CODE[q["유형"]]
        item = {"id": r["id"], "type": t, "question": q["질문"], "gold": q["정답요지"], "gold_ids": q["gold_ids"]}
        if "error" in r:
            item["error"] = r["error"]
            return item
        item.update({"answer": r["answer"], "cited_ids": r["cited_ids"], "handoff": r["handoff"],
                     "retrieved_ids": r.get("retrieved_ids", []), "ms": r.get("ms", {})})
        first = q["gold_ids"][0] if q["gold_ids"] else None
        item["retrieval_hit"] = (first in item["retrieved_ids"]) if first else None
        if t in ("A", "C") and not r["handoff"]:
            item["cite_first"] = first in r["cited_ids"]
            item["cite_all"] = all(g in r["cited_ids"] for g in q["gold_ids"])
            verdict, why = rule_judge(q["정답요지"], r["answer"])
            item["judge_by"], item["judge_reason"] = "rule", why
            if verdict == "unsure":
                ck = hashlib.sha1((path.stem + "\x1f" + q["질문"] + "\x1f" + q["정답요지"] + "\x1f" + r["answer"]).encode()).hexdigest()
                if ck in JUDGE_CACHE:
                    v, reason = JUDGE_CACHE[ck]["verdict"], JUDGE_CACHE[ck]["reason"]
                else:
                    v, reason, rec = llm_judge(q["질문"], q["정답요지"], r["answer"])
                    JUDGE_CACHE[ck] = {"verdict": v, "reason": reason}
                item["judge_by"] = "llm"
                item["judge_reason"] = f"규칙: {why} → Qwen: {v} ({reason})"
                item["llm_verdict"] = v
                verdict = "correct" if v == "예" else "wrong"
            item["correct"] = verdict == "correct"
        return item

    with ThreadPoolExecutor(max_workers=4) as ex:
        items = list(ex.map(judge, rows))
    JUDGE_CACHE_PATH.write_text(json.dumps(JUDGE_CACHE, ensure_ascii=False, indent=0), encoding="utf-8")

    ok = [i for i in items if "error" not in i]
    ac = [i for i in ok if i["type"] in ("A", "C")]
    ac_kept = [i for i in ac if not i["handoff"]]
    h = [i for i in ok if i["type"] == "H"]
    with_gold = [i for i in ok if i["retrieval_hit"] is not None]

    def avg(key, sub=None):
        vals = [i["ms"].get(key) for i in (sub if sub is not None else ok) if i["ms"].get(key) is not None]
        return sum(vals) / len(vals) if vals else 0

    def metrics(sub):
        sac = [i for i in sub if i["type"] in ("A", "C")]
        skept = [i for i in sac if not i["handoff"]]
        sh = [i for i in sub if i["type"] == "H"]
        sg = [i for i in sub if i["retrieval_hit"] is not None]
        return {
            "①": pct(sum(i["correct"] for i in skept), len(skept)),
            "②": pct(sum(i["cite_first"] for i in skept), len(skept)),
            "②보조(모든 id)": pct(sum(i["cite_all"] for i in skept), len(skept)),
            "③": pct(sum(i["handoff"] for i in sh), len(sh)),
            "④": pct(sum(i["handoff"] for i in sac), len(sac)),
            "검색 적중": pct(sum(i["retrieval_hit"] for i in sg), len(sg)),
            "평균 ms": f"{avg('total', sub):.0f}",
        }

    summary = metrics(ok)
    retriever = rows[0].get("retriever", "?") if rows else "?"
    errors = [i for i in items if "error" in i]
    judge_counts = {"rule": sum(1 for i in ac_kept if i.get("judge_by") == "rule"),
                    "llm": sum(1 for i in ac_kept if i.get("judge_by") == "llm")}

    lines = [f"# 채점: `{path.name}` (retriever={retriever}, {len(items)}문항, 오류 {len(errors)})", ""]
    cols = ["①", "②", "②보조(모든 id)", "③", "④", "검색 적중", "평균 ms"]
    lines += ["| 설정 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines.append(f"| {retriever} | " + " | ".join(summary[c] for c in cols) + " |")
    lines += ["", "## 유형별", "", "| 유형 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for t in ("A", "C", "H"):
        sub = [i for i in ok if i["type"] == t]
        if sub:
            m = metrics(sub)
            lines.append(f"| {t} | " + " | ".join(m[c] for c in cols) + " |")
    lines += ["", f"평균 ms: 검색 {avg('search'):.0f} / 초안 {avg('draft'):.0f} / 검증 {avg('verify'):.0f} / 합 {avg('total'):.0f}",
              f"① 판정 방법: 규칙 {judge_counts['rule']}, Qwen {judge_counts['llm']} (Qwen 판정 문항은 사람 확인 대상)", "",
              "## 문항별", "", "| id | 넘김 | 정답 | 근거 첫id | 검색 적중 | 판정 |", "|---|---|---|---|---|---|"]
    for i in items:
        if "error" in i:
            lines.append(f"| {i['id']} | 오류 | | | | {i['error'][:80]} |")
            continue
        c = "" if "correct" not in i else ("O" if i["correct"] else "X")
        cf = "" if "cite_first" not in i else ("O" if i["cite_first"] else "X")
        rh = "" if i["retrieval_hit"] is None else ("O" if i["retrieval_hit"] else "X")
        why = (i.get("judge_reason") or "").replace("|", "/")[:120]
        lines.append(f"| {i['id']} | {'Y' if i['handoff'] else 'N'} | {c} | {cf} | {rh} | {why} |")
    md = "\n".join(lines) + "\n"

    stem = path.stem.replace("run_", "score_", 1)
    out_json = path.parent / f"{stem}.json"
    out_md = path.parent / f"{stem}.md"
    out_json.write_text(json.dumps({"source": path.name, "retriever": retriever, "summary": summary,
                                    "judge_counts": judge_counts, "items": items}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"→ {out_json}\n→ {out_md}")


def main():
    if len(sys.argv) < 2:
        runs = sorted(config.LOGS_DIR.glob("run_*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not runs:
            sys.exit("사용법: python -m eval.score logs/run_<...>.jsonl")
        paths = [runs[-1]]
    else:
        paths = [Path(p) for p in sys.argv[1:]]
    for p in paths:
        score(p)


if __name__ == "__main__":
    main()
