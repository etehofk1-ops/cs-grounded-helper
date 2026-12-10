"""두 단계 답하기: 빠른 모델 초안(draft) → 기본 모델 검증(verify)."""
import json
import re
import time

from app import config, qwen, retrieve_agent, retrieve_autorag, retrieve_basic

RETRIEVERS = {
    "basic": lambda q, qid=None: retrieve_basic.retrieve(q, top_k=5),
    # 공정 비교용: lite가 검증에 넘기는 문단 수(평균 약 20개)에 맞춘 기본 검색
    "basic20": lambda q, qid=None: retrieve_basic.retrieve(q, top_k=20),
    "autorag": lambda q, qid=None: retrieve_autorag.retrieve(q, mode="lite", top_k=5),
    # agent: qid가 있고 logs/agent_raw/<qid>.json이 있으면 cached, 아니면 live(문항당 약 2분)
    "agent": lambda q, qid=None: retrieve_agent.retrieve(q, qid=qid, mode="auto"),
    # hybrid: 빠른 답은 AutoRAG lite 근거로, 검증은 lite + AutoRAG Agent 근거를 합쳐서.
    "hybrid": lambda q, qid=None: retrieve_hybrid(q, qid),
}


def retrieve_hybrid(question: str, qid: str | None = None, on_progress=None) -> dict:
    """AutoRAG lite(1~2초)로 빠른 초안을 쓰고, AutoRAG Agent가 더 깊게 찾은 근거를 더해 검증한다.
    lite가 놓친 문단(예외 조건·적용 범위)을 Agent가 찾으면 검증이 넘김을 판단할 재료가 생긴다."""
    lite = retrieve_autorag.retrieve(question, mode="lite", top_k=5)
    if on_progress is None:
        agent = retrieve_agent.retrieve(question, qid=qid, mode="auto")
    else:
        agent = retrieve_agent.retrieve(question, qid=qid, mode="auto", on_progress=on_progress)
    seen, merged = set(), []
    for p in lite["passages"] + agent["passages"]:
        if p["id"] not in seen:
            seen.add(p["id"])
            merged.append(p)
    return {
        "retriever": "hybrid",
        "ids": [p["id"] for p in merged],
        "lite_ids": lite["ids"],
        "agent_ids": agent["ids"],
        "added_by_agent": [i for i in agent["ids"] if i not in set(lite["ids"])],
        "agent_answer": agent.get("agent_answer", ""),
        "results": agent.get("results", []),
        "progress": agent.get("progress", []),
        "search_mode": agent.get("search_mode") or agent.get("mode"),
        "passages": merged,
        "draft_passages": lite["passages"],
        "ms": round(lite["ms"] + agent["ms"], 1),
        "ms_parts": {"lite": lite["ms"], "agent": agent["ms"]},
        "command": f'{lite["command"]}  +  {agent["command"]}',
    }

DRAFT_SYSTEM = """너는 쇼핑몰 '결마켓' 고객센터 상담 보조다. 아래 [근거 문단]만 보고 고객 질문에 답한다.
- 문단 앞의 [XX-NN]이 근거 id다. 답을 정하는 문단 id를 cited_ids 맨 앞에 두고, 보조 문단을 뒤에 둔다.
- 금액·기간·가능/불가를 분명히 적는다. 문단에 없는 내용은 지어내지 않는다.
- 근거가 모자라면 confidence를 낮게 둔다.
출력은 JSON 하나: {"answer": "고객에게 보낼 답(한국어 1~3문장)", "cited_ids": ["XX-NN", ...], "confidence": 0.0~1.0}"""

VERIFY_SYSTEM = """너는 쇼핑몰 '결마켓' 고객센터 답변 검증자다. [근거 문단]과 [초안]을 보고 최종 답을 정한다.
판단 원칙:
1. 상품 상세의 특약(상품별 특약)이 공통 정책보다 먼저다.
2. 공지(정책 변경)는 시행일·적용 기간을 확인해 맞으면 옛 FAQ나 바뀌기 전 본문보다 먼저다. 날짜 기준(결제일·배송 완료일·구매 확정일 등)을 문단이 정한 대로 쓴다.
3. 문서끼리 어긋나도 1·2 우선순위로 풀리면 답하고, conflict.resolution을 "policy"로, conflict.note에 무엇을 따랐는지 적는다.
4. 다음이면 handoff=true(상담원에게 넘김):
   - 우선순위로 풀 수 없게 문서끼리 어긋날 때
   - 답에 필요한 값·조건이 문서에 없을 때(문서 적용 범위 밖, 개별 주문·회원 정보 조회, 문서에 없는 서비스 포함)
   - 문서가 상담원이 확인·판단한다고 정한 경우(불량 판정, 비용·기간에 동의하지 않음, 환불 지연·금액 문의, 본인 확인 등)
   - 근거가 약해 답을 확정할 수 없을 때
   답하기 전에 아래 다섯 가지를 차례로 점검하고, 하나라도 걸리면 넘긴다(넘김 기준):
   (가) 적용 범위: 질문의 구매처·상품·대상이 문서가 다루는 범위 안인가(문서는 결마켓 자사몰 주문 기준).
   (나) 서비스 존재: 고객이 말한 서비스·혜택이 FAQ에만 있고 정책 문서·공지에 없으면 지금도 하는지 확정할 수 없다.
   (다) 기한: 고객이 문서의 신청·알림 기한을 이미 넘겼고, 기한 뒤 처리를 문서가 정하지 않았다.
   (라) 고객 동의: 고객이 비용·조건을 받아들이지 않거나 항의·요구를 한다.
   (마) 예외의 값: 우선순위로 이긴 문단이 있어도, 다른 문단이 예외 조건(수치·상태 기준)을 두는데 그 판단에 필요한 값이 문서나 질문에 없다.
   넘길 때도 final_answer에는 고객에게 할 안내(상담원이 확인한다는 말과 문서로 확실한 부분)를 적는다.
5. 초안이 틀렸으면 고치고 changed_from_draft=true. cited_ids는 답을 정하는 문단을 맨 앞에 둔다. 근거 문단에 있는 id만 쓴다.
출력은 JSON 하나:
{"final_answer": "...", "cited_ids": ["XX-NN"], "handoff": false, "handoff_reason": "",
 "conflict": {"found": false, "ids": [], "resolution": "none", "note": ""},
 "agent_summary": {"customer_ask": "", "what_docs_say": "", "human_decides": ""},
 "changed_from_draft": false}
resolution 값은 "policy" | "handoff" | "none" 중 하나."""


def _passages_text(passages: list[dict]) -> str:
    return "\n\n".join(f'[{p["id"]}] ({p["title"]})\n{p["text"]}' for p in passages)


def _norm_ids(ids, valid: set[str]) -> list[str]:
    out = []
    for i in ids or []:
        i = str(i).strip().strip("[]")
        if i in valid and i not in out:
            out.append(i)
    return out


def search(question: str, retriever: str, qid: str | None = None) -> dict:
    return RETRIEVERS[retriever](question, qid)


def draft(question: str, passages: list[dict]) -> tuple[dict, dict]:
    user = f"[오늘 날짜] {config.today()}\n\n[근거 문단]\n{_passages_text(passages)}\n\n[고객 질문]\n{question}"
    data, rec = qwen.chat_json(DRAFT_SYSTEM, user, config.QWEN_FAST_MODEL, "draft", thinking=False)
    valid = {p["id"] for p in passages}
    out = {
        "answer": str(data.get("answer", "")),
        "cited_ids": _norm_ids(data.get("cited_ids"), valid),
        "confidence": data.get("confidence"),
    }
    return out, rec


def verify(question: str, draft_out: dict, passages: list[dict], agent_answer: str = "") -> tuple[dict, dict]:
    extra = f"\n\n[에이전트 초안(AutoRAG Agent 답, 참고용)]\n{agent_answer}" if agent_answer else ""
    user = (
        f"[오늘 날짜] {config.today()}\n\n[근거 문단]\n{_passages_text(passages)}\n\n[고객 질문]\n{question}\n\n"
        f"[초안]\n{json.dumps(draft_out, ensure_ascii=False)}{extra}"
    )
    data, rec = qwen.chat_json(VERIFY_SYSTEM, user, config.QWEN_MODEL, "verify", thinking=config.QWEN_VERIFY_THINKING)
    valid = {p["id"] for p in passages}
    conflict = data.get("conflict") or {}
    summary = data.get("agent_summary") or {}
    out = {
        "final_answer": str(data.get("final_answer", "")),
        "cited_ids": _norm_ids(data.get("cited_ids"), valid),
        "handoff": bool(data.get("handoff", False)),
        "handoff_reason": str(data.get("handoff_reason", "") or ""),
        "conflict": {
            "found": bool(conflict.get("found", False)),
            "ids": _norm_ids(conflict.get("ids"), valid),
            "resolution": conflict.get("resolution", "none") or "none",
            "note": str(conflict.get("note", "") or ""),
        },
        "agent_summary": {
            "customer_ask": str(summary.get("customer_ask", "") or ""),
            "what_docs_say": str(summary.get("what_docs_say", "") or ""),
            "human_decides": str(summary.get("human_decides", "") or ""),
        },
        "changed_from_draft": bool(data.get("changed_from_draft", False)),
    }
    # 화면(/api/verify·Agent 스트림)과 평가(answer)가 같은 길을 타도록 안전장치는 검증 안에서 건다
    if config.HANDOFF_GUARD:
        out = handoff_guard(out)
        # 안전장치가 넘김으로 바꾼 건은 고객 질문 칸이 비어 있을 수 있어 질문 원문으로 채운다
        if out.get("guarded") and not out["agent_summary"].get("customer_ask"):
            out["agent_summary"] = {**out["agent_summary"], "customer_ask": question}
    return out, rec


# 넘김 안전장치: 검증 모델이 답 문장에서는 "상담원에게 요청하세요"처럼 사람 확인을 안내하면서
# handoff 표시를 빠뜨리는 경우가 있다. 오늘 60문항 실행 로그(H09·H15)에서 이 실패를 보고 만든 규칙이다.
# 문항 번호나 정답을 보지 않고 '답 문장이 스스로 사람에게 미룬다'는 신호만 보지만, 개발용 문항을 보고 만들었으므로
# 효과는 처음 보는 19문항 결과(README)로 따로 확인했다.
# "고객센터로 연락"은 문서가 정상 안내로 쓰는 말이라(C12·A14) 넣지 않았다.
HANDOFF_PAT = re.compile(
    r"상담원(에게|께|과|이)[^.。]{0,20}(요청|문의|확인|연결|안내|판단)"
    r"|(판매자|판매처|오픈마켓|입점\s*업체|입점사)[^.。]{0,20}(문의|연락|확인)"
)


def handoff_guard(final: dict) -> dict:
    if final.get("handoff"):
        return final
    m = HANDOFF_PAT.search(final.get("final_answer", "") or "")
    if not m:
        return final
    out = dict(final)
    out["handoff"] = True
    out["handoff_reason"] = f"넘김 안전장치: 답 문장이 사람 확인을 안내함(\"{m.group(0)}\")"
    out["guarded"] = True
    # 상담원 카드가 비지 않게: 검증이 넘기지 않아 요약이 비었으면 답 문장과 남은 판단을 채운다
    summ = dict(out.get("agent_summary") or {})
    if not summ.get("what_docs_say"):
        summ["what_docs_say"] = out.get("final_answer", "")
    if not summ.get("human_decides"):
        summ["human_decides"] = "답 문장이 상담원 확인을 안내함. 문서로 확정할 수 없는 부분을 상담원이 판단"
    out["agent_summary"] = summ
    return out


def answer(question: str, retriever_name: str = "basic", qid: str | None = None) -> dict:
    t0 = time.perf_counter()
    search_res = search(question, retriever_name, qid)
    passages = search_res["passages"]
    # hybrid는 빠른 초안을 lite 근거만으로 쓴다(실제 화면에서 먼저 보이는 답과 같게).
    d, d_rec = draft(question, search_res.get("draft_passages", passages))
    # 검색 방식만 바꿔 비교하려고 Agent가 낸 답은 검증에 넣지 않는다(화면·로그에만 남김).
    # H01에서 Agent의 단정("세탁 후 교환 불가")이 검증을 끌고 가 넘김을 놓친 것을 보고 정함.
    v, v_rec = verify(question, d, passages)  # 넘김 안전장치는 verify 안에서(HANDOFF_GUARD)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "question": question,
        "retriever": retriever_name,
        "search": {k: v_ for k, v_ in search_res.items() if k != "passages"},
        "passages": passages,
        "draft": d,
        "final": v,
        "answer": v["final_answer"],
        "cited_ids": v["cited_ids"],
        "handoff": v["handoff"],
        # agent cached면 search ms는 Agent를 미리 돌린 시간(기록값)
        "ms": {"search": search_res["ms"], "draft": d_rec["ms"], "verify": v_rec["ms"], "total": total_ms},
        "qwen_calls": [d_rec, v_rec],
    }
