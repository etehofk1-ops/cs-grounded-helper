"""정책 문서를 [XX-NN] 태그 문단 단위로 나눈다."""
import re

from app import config

TAG_RE = re.compile(r"^\[([A-Z]{2}-\d{2})\]\s*")
ID_RE = re.compile(r"\[([A-Z]{2}-\d{2})\]")

# 문서 파일의 (이름, 수정 시각, 크기)가 바뀌면 다시 읽는다(문서 갱신 시연에서 문단이 늘었다 줄었다 한다).
_cache: dict = {"sig": None, "paras": [], "index": {}}


def _files():
    return sorted(config.DOCS_DIR.glob("*.md"))


def _signature(files) -> tuple:
    out = []
    for path in files:
        st = path.stat()
        out.append((path.name, st.st_mtime_ns, st.st_size))
    return tuple(out)


def _parse(files) -> list[dict]:
    paras: list[dict] = []
    for path in files:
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


def load() -> list[dict]:
    files = _files()
    sig = _signature(files)
    if sig != _cache["sig"]:
        paras = _parse(files)
        _cache.update(sig=sig, paras=paras, index={p["id"]: p for p in paras})
    return _cache["paras"]


def _index() -> dict:
    load()
    return _cache["index"]


def get(pid: str) -> dict | None:
    return _index().get(pid)


def all_ids() -> list[str]:
    return [p["id"] for p in load()]
