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

_TRIAL = "/Users/eteho/Projects/에테호랩스/career/hackathon/Qwen_AutoRAG_2026/_trial_mac"
AUTORAG_BIN = os.getenv("AUTORAG_BIN", f"{_TRIAL}/pkg217/node_modules/.bin/autorag")
AUTORAG_HOME_DIR = os.getenv("AUTORAG_HOME_DIR", f"{_TRIAL}/home_qwen3_217")
AUTORAG_PATH_PREFIX = os.getenv("AUTORAG_PATH_PREFIX", f"{_TRIAL}/workspace/.autorag/bin")

DOCS_DIR = ROOT / "data" / "policy_docs"
QUESTIONS_CSV = ROOT / "data" / "test_questions.csv"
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
