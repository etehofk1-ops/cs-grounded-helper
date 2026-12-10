# 근거 상담 도우미 — 근거를 달아 답하고, 풀 수 없으면 상담원에게 넘기는 쇼핑몰 상담 AI

Build with Qwen AutoRAG 해커톤(2026-12-10) 자유 아이디어 트랙 출품작입니다.

![상담 화면](docs/screens/hero.png)

## 문제

쇼핑몰 상담 AI가 가장 자주 틀리는 곳은 답이 아니라 근거입니다. 상품 상세의 특약, 예전에 써 둔 FAQ, 시행일이 있는 공지가 서로 다른 말을 하는 곳에서 AI는 엉뚱한 문단을 잡고도 자신 있게 답합니다. 반품된다고 안내했다가 뒤집으면 고객도 잃고 비용도 생깁니다.

이 도우미는 세 가지를 합니다.

1. 답마다 근거 문단 id를 달고, 누르면 원문 문단을 보여 줍니다.
2. 문서끼리 어긋나면 우선순위(상품 특약 → 시행 중인 공지 → 공통 정책 → FAQ)로 풀고, 무엇을 따랐는지 밝힙니다.
3. 우선순위로도 풀 수 없거나 판단에 필요한 값이 문서에 없으면 답하지 않고 상담원에게 넘기며, 상담원이 바로 볼 요약을 남깁니다.

1차 상담은 도우미가 맡고, 넘긴 건은 상담원이 요약과 근거 문단을 보고 바로 이어받는 쓰임을 생각했습니다.

빠른 모델이 먼저 답을 보여 주고(회색 "검증 중"), 큰 모델이 근거와 맞춰 검증한 뒤 확정하거나 바꿉니다(초록 확정 · 주황 어긋남을 정책으로 풂 · 빨강 상담원 넘김).

## 세 장면

| 장면 | 질문 | 도우미가 한 일 |
|---|---|---|
| 특약 우선 (C04) | 차렵이불 비닐 뜯고 2주 썼는데 반품되나요? | 공통 정책(밀봉을 뜯으면 불가) 대신 상품 특약 PD-02(30일 체험)를 근거로 반품 가능, 왕복 7,000원이라고 답함 |
| 시행일 공지 우선 (C05) | 오늘 제주로 4만 원 주문하면 배송비는? | 옛 FAQ(제주 무료)와 정책·12월 공지가 어긋남 → 공지와 정책을 따라 기본 배송비는 행사로 무료, 제주 추가 3,000원이라고 답함 |
| 상담원 넘김 (H01) | 리넨 셔츠가 첫 세탁에 5% 줄었어요. 교환되나요? | 특약(세탁 뒤 교환 불가)과 사이즈 안내(수축률 초과 시 1회 교환)가 어긋나고 상품 수축률 값이 문서에 없어 상담원에게 넘기고 요약을 남김 |

## 구조

```mermaid
flowchart LR
  Q[고객 질문] --> S{검색}
  S -->|기본| B[BM25]
  S -->|AutoRAG| L[autorag lite retrieve]
  S -->|AutoRAG Agent| A[autorag search<br/>Qwen이 검색을 계획·판단]
  B & L & A --> P[근거 문단]
  P --> D[Qwen 빠른 초안<br/>qwen3.8-flash]
  D --> V[Qwen 검증<br/>qwen3.7-plus]
  V -->|근거로 확정| OK[답 + 근거 id]
  V -->|우선순위로 풂| R[답 + 따른 규칙]
  V -->|풀 수 없음·값 없음| H[상담원 넘김 + 요약]
```

## 쓴 모델과 용도

| 모델 | 어디서 | 하는 일 |
|---|---|---|
| qwen3.8-flash (Qwen API) | `app/pipeline.py` 초안 | 근거 문단만 보고 빠른 첫 답과 근거 id를 냄 |
| qwen3.7-plus (Qwen API) | `app/pipeline.py` 검증 | 우선순위·넘김 기준 다섯 가지로 초안을 검증해 확정·수정·넘김을 정하고, 넘길 때 상담원 요약을 씀 |
| qwen3.7-plus (Qwen API) | AutoRAG Agent 설정 `model`·`queryDecomposition`·`jev` | Agent가 질의를 나누고 검색 결과를 고르는 판단 모델 |
| Qwen3-Embedding-0.6B (로컬) | AutoRAG 색인 `minSync.embedder` | 정책 문서 색인 임베딩 |
| qwen3.7-plus (Qwen API) | `eval/score.py` | 규칙으로 판정하지 못한 문항의 정답 여부 보조 판정(사람 확인 대상으로 표시) |

Qwen API는 OpenAI 호환 엔드포인트로 부르고, 모든 호출을 모델·용도·시간·토큰과 함께 화면의 "호출 기록" 탭과 실행 로그에 남깁니다.

## AutoRAG Agent를 쓰는 곳

- `app/retrieve_agent.py`가 AutoRAG CLI의 `autorag search <질문> --json --mode local`을 부릅니다. Agent는 Qwen(qwen3.7-plus)을 판단 모델로 써서 여러 방식으로 검색하고, 근거가 있는 파일과 줄 범위를 돌려줍니다.
- 돌려받은 줄 범위를 정책 문서의 문단 id(`[RT-02]` 같은 태그)로 바꿔 검증 단계에 넘깁니다. Agent가 낸 답은 화면과 로그에 참고로만 보여 주고 검증에는 넣지 않습니다. H01에서 Agent의 단정("세탁 후 교환 불가")이 검증을 끌고 가 넘김을 놓친 것을 보고 정했습니다. 확정은 검증 단계가 합니다.
- 화면에서 "AutoRAG Agent"를 고르면 Agent를 그 자리에서 실제로 실행하며 진행 줄을 실시간으로 보여 줍니다(60문항 원본 실행 평균 약 90초, 문항에 따라 44~206초). 시연 영상의 Agent 장면이 이 실제 실행이며, 기다리는 구간만 빨리 감았습니다.
- 60문항 비교에서는 Agent를 문항마다 한 번 실행한 원본 출력을 `logs/agent_raw/`에 남기고, 그 결과로 검증을 돌립니다.
- 비교용 `autorag lite retrieve`(모델 없이 검색만)도 같은 문서 색인으로 씁니다.

## 결과: 같은 60문항, 세 가지 검색

{결과표: eval/build_compare.py가 만든 logs/compare.json 기준, 방식마다 {n}회 반복해 합친 값과 회차별 범위}

60문항은 문서로 답할 것 30, 조건에 따라 답이 바뀌는 것 15, 넘겨야 할 것 15로 직접 만들었습니다(`data/test_questions.csv`, 질문마다 정답 요지와 정답 근거 id). 지표 정의는 `docs/scoring.md`에 있습니다.

- ① 정답률: 넘기지 않고 답한 문항 중 정답 요지와 맞는 비율
- ② 근거 일치: 넘기지 않고 답한 문항 중 답이 단 근거 id에 정답의 첫 근거 id(답을 정하는 문단)가 들어 있는 비율
- ③ 넘길 것 넘김: 넘겨야 할 15문항 중 넘긴 비율
- ④ 괜히 넘김: 답할 수 있는 45문항 중 넘겨 버린 비율(낮을수록 좋음)

③과 ④를 같이 재서 "무조건 넘기기"로 점수를 올릴 수 없게 했습니다. 같은 설정도 실행마다 답이 조금 달라져서(temperature 0이어도) 한 번 숫자가 아니라 반복 합산과 범위를 적었습니다.

## 실행

macOS, Python 3.12, Node(AutoRAG CLI)에서 돌렸습니다.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # QWEN_API_KEY, QWEN_BASE_URL(Alibaba Cloud Model Studio, OpenAI 호환), 필요하면 AUTORAG_BIN·AUTORAG_HOME_DIR·AUTORAG_PATH_PREFIX
```

AutoRAG CLI(`@autorag/librarian` 2.17.0)를 설치하고 위치를 `.env`의 `AUTORAG_BIN`에 적습니다. 문서 색인을 만듭니다.

```bash
npm i @autorag/librarian@2.17.0
cp -r autorag_home.example autorag_home   # config.json 안의 <저장소 절대경로>를 바꾼다
AUTORAG_HOME=$PWD/autorag_home AUTORAG_CONFIG=$PWD/autorag_home/config.json npx autorag refresh
```

상담 화면과 평가:

```bash
.venv/bin/python -m app.server                                 # http://localhost:8765
.venv/bin/python -m eval.run_eval --retriever basic            # basic | autorag | agent
.venv/bin/python -m eval.score                                 # 가장 최근 실행 채점
.venv/bin/python -m eval.build_compare --since 20261210_131200 # 반복 실행을 합쳐 비교표
```

## 실제와 모의

- 실제: Qwen API 호출, AutoRAG 검색과 Agent 실행, 채점 숫자. 모두 2026-12-10 행사 중 실행한 로그(`logs/`)입니다.
- 모의: 정책 문서 8개와 질문 60개는 공개된 교환·반품 안내와 표준약관의 형식을 참고해 새로 쓴 가상 쇼핑몰 '결마켓' 자료입니다. 실제 회사 자료는 쓰지 않았습니다. 상담원 넘김은 화면 표시와 요약까지입니다.

## 다음 판

{시간 안에 못 한 것 1~3줄}

## AI 사용 표시

코드는 Claude Code와 함께 썼습니다. 문서·질문 설계, 넘김 기준, 결과 해석은 사람이 정했습니다.
