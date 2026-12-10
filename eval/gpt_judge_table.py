"""다른 회사 모델(OpenAI gpt-6.2-astra, Codex CLI 읽기 전용)이 다시 판정한 결과로 ①을 다시 센다.
규칙으로 판정한 문항은 그대로 두고, Qwen이 판정한 문항만 GPT 판정(예만 정답)으로 바꾼다.
python -m eval.gpt_judge_table logs/judge_gpt_60.csv --since 20261210_131200 --retrievers basic,autorag,...
키는 sha1(질문·정답요지·답) 앞 10자(eval 판정 재료는 _codex/R4/build_items.py와 같은 방식)."""
import argparse, csv, hashlib, json
from pathlib import Path
from eval.build_compare import runs_for, LOGS, label_of


def key(it):
    return hashlib.sha1((it["question"] + "\x1f" + it["gold"] + "\x1f" + it["answer"]).encode()).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--since", default="20261210_131200")
    ap.add_argument("--retrievers", default="basic,basic20,autorag,agent,hybrid,autorag-flashverify,hybrid-guard")
    ap.add_argument("--out", default="compare_gptjudge.json")
    a = ap.parse_args()
    gpt = {r["key"]: r["verdict"] for r in csv.DictReader(open(a.csv, encoding="utf-8"))}
    rows = []
    for r in a.retrievers.split(","):
        q_ok = g_ok = n = miss = 0
        per = []
        for run in runs_for(r, a.since):
            sj = LOGS / run.name.replace("run_", "score_").replace(".jsonl", ".json")
            d = json.loads(sj.read_text(encoding="utf-8"))
            kept = [i for i in d["items"] if "error" not in i and i["type"] in ("A", "C") and not i["handoff"]]
            qo = sum(i["correct"] for i in kept)
            go = 0
            for i in kept:
                if i.get("llm_verdict") is None:
                    go += i["correct"]
                else:
                    v = gpt.get(key(i))
                    if v is None:
                        miss += 1
                        go += i["correct"]
                    else:
                        go += v == "예"
            q_ok += qo; g_ok += go; n += len(kept); per.append(go / len(kept) if kept else 0)
        rows.append({"key": r, "label": label_of(r), "n_runs": len(per), "n": n,
                     "acc_qwen": f"{q_ok}/{n}", "acc_qwen_p": round(q_ok / n, 4) if n else None,
                     "acc_gpt": f"{g_ok}/{n}", "acc_gpt_p": round(g_ok / n, 4) if n else None,
                     "acc_gpt_range": [round(min(per), 4), round(max(per), 4)] if per else None, "not_found": miss})
        x = rows[-1]
        print(f'{x["label"]}: Qwen 판정 {x["acc_qwen"]} ({x["acc_qwen_p"]:.0%}) / GPT 판정 {x["acc_gpt"]} ({x["acc_gpt_p"]:.0%}, {x["acc_gpt_range"][0]:.0%}~{x["acc_gpt_range"][1]:.0%}) 못 찾음 {miss}')
    (LOGS / a.out).write_text(json.dumps({"note": "①만 다시 셈. 규칙 판정은 그대로, Qwen 판정 문항은 GPT 판정(예=정답)으로 바꿈", "rows": rows},
                                         ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
