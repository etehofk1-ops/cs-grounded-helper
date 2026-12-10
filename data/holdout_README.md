# 처음 보는 문항 19개 (holdout)

- 만든 방법: 다른 회사 모델(Google Gemini, Antigravity CLI `gemini-4-neon-xhigh`)에게 정책 문서 8개만 주고 새 평가 문항 20개를 쓰게 했다. 이 저장소의 프롬프트·코드·60문항은 보여 주지 않았다(작성 지시문은 대회 작업 폴더에 보관).
- 정답지 검수: 또 다른 모델(OpenAI gpt-6.2-astra, Codex CLI 읽기 전용)이 20문항을 문서와 직접 대조했다. 18개 맞음, 1개 틀림, 1개 애매.
  - X08(현금영수증 신청 기한): 기한이 FAQ에만 있어 '넘김'으로 고침(넘김 기준 (나) FAQ에만 있는 서비스).
  - X10(단골 적립률): 구매 확정 당시 등급이 질문에 없어 정답이 갈림 → 채점에서 뺌.
  - 위 두 결정은 도우미 실행 결과를 보기 전에 정했다(검수 결과 13:54, 결과 확인은 그 뒤).
- 구성(수정 뒤 19개): 답함 7 · 조건 5 · 넘김 7(X08 포함). 실행·채점: `QUESTIONS_CSV=data/holdout_questions.csv python -m eval.run_eval --retriever <검색> --tag holdout`.
