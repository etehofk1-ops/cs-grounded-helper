"""정책 문서를 [XX-NN] 태그 문단 단위로 나눈다."""
import re
from functools import lru_cache

from app.config import DOCS_DIR

TAG_RE = re.compile(r"^\[([A-Z]{2}-\d{2})\]\s*")
ID_RE = re.compile(r"\[([A-Z]{2}-\d{2})\]")


@lru_cache(maxsize=1)
def load() -> list[dict]:
    paras: list[dict] = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = next((l.lstrip("# ").strip() for l in lines if l.startswith("# ")), path.stem)
        cur = None
        for line in lines:
            m = TAG_RE.match(line)
            if m:
                cur = {"id": m.group(1), "doc": path.name, "title": title, "text": line[m.end():].strip()}
                paras.append(cur)
            elif cur is not None:
                if line.startswith("#"):
                    cur = None
                elif line.strip():
                    cur["text"] += "\n" + line.strip()
    return paras


@lru_cache(maxsize=1)
def _index() -> dict:
    return {p["id"]: p for p in load()}


def get(pid: str) -> dict | None:
    return _index().get(pid)


def all_ids() -> list[str]:
    return [p["id"] for p in load()]
