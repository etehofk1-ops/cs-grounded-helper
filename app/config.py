"""설정: .env 에서 읽는다. 키 값은 어디에도 출력하지 않는다."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3.7-plus")
QWEN_FAST_MODEL = os.getenv("QWEN_FAST_MODEL", "qwen3.8-flash")
# 검증 단계에서 생각 모드를 켤지(느리지만 어긋남 판단이 나을 수 있음)
QWEN_VERIFY_THINKING = os.getenv("QWEN_VERIFY_THINKING", "0") == "1"
# 넘김 안전장치(pipeline.handoff_guard). 12-10 14:3x 사용자 승인으로 기본 켬(끄려면 HANDOFF_GUARD=0)
HANDOFF_GUARD = os.getenv("HANDOFF_GUARD", "1") == "1"

# AutoRAG CLI 위치. 설치한 곳이 다르면 .env에 적는다(README 실행 절 참고).
AUTORAG_BIN = os.getenv("AUTORAG_BIN", "autorag")
AUTORAG_HOME_DIR = os.getenv("AUTORAG_HOME_DIR", str(ROOT / "autorag_home"))
AUTORAG_PATH_PREFIX = os.getenv("AUTORAG_PATH_PREFIX", "")

# 정책 문서 폴더. 평가 정본은 data/policy_docs, 다른 사본으로 돌릴 땐 환경 변수 DOCS_DIR
DOCS_DIR = Path(os.getenv("DOCS_DIR", str(ROOT / "data" / "policy_docs")))

# 문서 갱신 시연(DEMO_LIVE=1): 상담원 판단을 문서 사본에 덧붙이고 lite 색인을 새로 고친다.
# 평가 정본·평가용 lite 홈은 건드리지 않게, 켜면 문서·lite 홈을 demo_live/ 안 사본으로 바꾼다.
DEMO_LIVE = os.getenv("DEMO_LIVE", "0") == "1"
DEMO_DIR = ROOT / "demo_live"
if DEMO_LIVE:
    DOCS_DIR = DEMO_DIR / "docs"
    AUTORAG_HOME_DIR = str(DEMO_DIR / "home")
# 다른 문항 파일(예: 처음 보는 질문 data/holdout_questions.csv)로 돌릴 땐 환경 변수 QUESTIONS_CSV
QUESTIONS_CSV = Path(os.getenv("QUESTIONS_CSV", str(ROOT / "data" / "test_questions.csv")))
LOGS_DIR = ROOT / "logs"


def describe() -> dict:
    """화면·로그용 설정 요약(키는 있는지만)."""
    return {
        "model": QWEN_MODEL,
        "fast_model": QWEN_FAST_MODEL,
        "api_key_set": bool(QWEN_API_KEY),
        "base_url_set": bool(QWEN_BASE_URL),
    }


def today() -> str:
    """'오늘'을 묻는 질문용 기준일. TODAY=YYYY-MM-DD 로 고정할 수 있다."""
    import datetime

    return os.getenv("TODAY") or datetime.date.today().isoformat()
