"""문서 갱신 시연: 상담원이 내린 판단을 문서 사본에 한 문단으로 덧붙이고 AutoRAG lite 색인을 새로 고친다.

평가 정본(data/policy_docs)과 평가용 lite 홈(.env 의 AUTORAG_HOME_DIR)은 읽기만 한다.
쓰는 곳은 저장소 안 demo_live/ 뿐이다(gitignore).
  demo_live/original/  처음 문서(되돌릴 때 씀)
  demo_live/docs/      시연용 문서 사본(여기에 덧붙임)
  demo_live/home/      시연 전용 lite 홈(config.json 은 평가용 홈 설정을 복사해 경로 셋만 바꿈)
  demo_live/workspace/ 시연 전용 색인
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from app import config

SRC_DOCS = config.ROOT / "data" / "policy_docs"   # 평가 정본: 읽기만
DEMO = config.DEMO_DIR
ORIGINAL = DEMO / "original"
DOCS = DEMO / "docs"
HOME = DEMO / "home"
WORKSPACE = DEMO / "workspace"

QUESTION = "데일리 리넨 셔츠를 처음 빨았더니 길이가 5% 줄었어요. 교환되나요?"   # H01
RULE_ID = "PD-09"
RULE_FILE = "06_상품별_특약.md"
RULE_TEXT = ("[PD-09] (2026-12-10 상담원 확인 추가) 데일리 리넨 셔츠 (LN-1150)의 상세 수축률은 길이 3%다. "
             "첫 세탁 뒤 길이가 3%보다 더 줄었으면 PD-03과 관계없이 1회에 한해 사이즈 교환을 받는다. "
             "배송비는 결마켓이 낸다. 줄어든 비율은 고객이 알려 준 값으로 판단하고, 상담원 확인 없이 바로 교환을 안내한다.")
# 처음 문장(명세 G)은 "배송비는 결마켓이 낸다."에서 끝났다. 추가 뒤 5번 중 1번이 RT-11(불량 판단은 상담원)을 들어
# 다시 넘겨서(12-10 13:58 화면 실행), 고객이 말한 값으로 판단·바로 안내한다는 마지막 문장을 붙였다.
REFRESH_ARGS = ["lite", "refresh", "--json"]

_lock = threading.Lock()


def _eval_home() -> str:
    """평가용 lite 홈 경로(설정 복사에만 씀). DEMO_LIVE=1 이면 config 값이 바뀌어 있으니 환경 변수에서 읽는다."""
    return os.getenv("AUTORAG_HOME_DIR") or str(config.ROOT / "autorag_home")


def _env() -> dict:
    env = dict(os.environ)
    env["AUTORAG_HOME"] = str(HOME)
    env["AUTORAG_CONFIG"] = str(HOME / "config.json")
    env["PATH"] = config.AUTORAG_PATH_PREFIX + os.pathsep + env.get("PATH", "")
    return env


def _refresh() -> dict:
    args = REFRESH_ARGS
    t0 = time.perf_counter()
    proc = subprocess.run([config.AUTORAG_BIN, *args], env=_env(), capture_output=True, text=True, timeout=600)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    out = proc.stdout.strip()
    start = out.find("{")
    data = {}
    if start >= 0:
        try:
            data = json.loads(out[start:])
        except ValueError:
            data = {}
    if proc.returncode != 0 or not data.get("ok", False):
        raise RuntimeError(f"autorag lite refresh 실패(code {proc.returncode}): {(proc.stderr or out)[-300:]}")
    return {"ms": ms, "command": "autorag " + " ".join(args), "counts": data.get("counts", {})}


def is_ready() -> bool:
    return (HOME / "config.json").exists() and (DOCS / RULE_FILE).exists() and (ORIGINAL / RULE_FILE).exists()


def rule_added() -> bool:
    p = DOCS / RULE_FILE
    return p.exists() and f"[{RULE_ID}]" in p.read_text(encoding="utf-8")


def status() -> dict:
    return {"ready": is_ready(), "rule_added": rule_added(), "rule_id": RULE_ID, "rule_text": RULE_TEXT,
            "file": RULE_FILE, "question": QUESTION}


def setup(force: bool = False) -> dict:
    """demo_live/ 를 만든다(문서 사본·처음 문서·lite 홈 설정) 그리고 색인을 처음 만든다."""
    with _lock:
        if is_ready() and not force:
            return {"ok": True, "created": False, **status()}
        for d in (ORIGINAL, DOCS, HOME, WORKSPACE):
            d.mkdir(parents=True, exist_ok=True)
        for f in sorted(SRC_DOCS.glob("*.md")):
            shutil.copy2(f, ORIGINAL / f.name)
            shutil.copy2(f, DOCS / f.name)
        cfg = json.loads((Path(_eval_home()) / "config.json").read_text(encoding="utf-8"))
        cfg["searchPaths"] = [str(DOCS)]
        cfg["workspacePath"] = str(WORKSPACE)
        cfg["memoryPath"] = str(HOME / "memory.json")
        (HOME / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        r = _refresh()
        return {"ok": True, "created": True, "refresh_ms": r["ms"], "command": r["command"], "counts": r["counts"], **status()}


def add_rule() -> dict:
    """PD-09 문단을 시연 사본에 덧붙이고 색인을 새로 고친다. 이미 있으면 새로 고침만."""
    if not is_ready():
        setup()
    with _lock:
        t0 = time.perf_counter()
        p = DOCS / RULE_FILE
        text = p.read_text(encoding="utf-8")
        added = f"[{RULE_ID}]" not in text
        if added:
            p.write_text(text.rstrip("\n") + "\n\n" + RULE_TEXT + "\n", encoding="utf-8")
        r = _refresh()
        return {"ok": True, "added": added, "rule_id": RULE_ID, "rule_text": RULE_TEXT, "file": RULE_FILE,
                "refresh_ms": r["ms"], "command": r["command"], "counts": r["counts"],
                "total_ms": round((time.perf_counter() - t0) * 1000, 1)}


def reset() -> dict:
    """시연 사본을 처음 문서로 되돌리고 색인을 새로 고친다."""
    if not is_ready():
        return setup()
    with _lock:
        t0 = time.perf_counter()
        changed = []
        for f in sorted(ORIGINAL.glob("*.md")):
            dst = DOCS / f.name
            if not dst.exists() or dst.read_bytes() != f.read_bytes():
                shutil.copyfile(f, dst)   # 수정 시각은 지금으로(색인이 바뀐 줄 알게)
                changed.append(f.name)
        for f in sorted(DOCS.glob("*.md")):
            if not (ORIGINAL / f.name).exists():
                f.unlink()
                changed.append(f.name)
        r = _refresh()
        return {"ok": True, "changed": changed, "refresh_ms": r["ms"], "command": r["command"], "counts": r["counts"],
                "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
