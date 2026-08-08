"""파이프라인 트레이스 — 계측을 나중에 붙이지 않고 처음부터 넣는다.

에이전트 파이프라인은 단계마다 실패 방식이 다르다(선별이 잘못됐는지, 도구 계산이
틀렸는지, LLM이 숫자를 지어냈는지). 총 지연이나 최종 출력만 남기면 어느 단계가
문제였는지 사후에 알 수 없어서, 단계별로 지연·토큰·도구 호출·판정을 전부 남긴다.

한 줄 = 한 단계(JSONL). 요약은 summarize()가 단계별 p50/p95와 실패율로 접는다.
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Trace:
    """실행 하나의 트레이스. with trace.step(...)으로 단계를 감싼다."""

    def __init__(self, path: Path, run_id: str, meta: dict | None = None):
        self.path = Path(path)
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self._write({"type": "run_start", "run_id": run_id, "meta": meta or {}})

    def _write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        self._f.flush()   # 중간에 죽어도 여기까지는 남아야 진단이 된다

    @contextmanager
    def step(self, name: str, **fields):
        """단계 하나를 계측한다. 예외가 나도 지연과 오류를 기록하고 다시 던진다."""
        t0 = time.perf_counter()
        rec = {"type": "step", "run_id": self.run_id, "step": name, **fields}
        box: dict = {}
        try:
            yield box
        except Exception as e:
            rec.update({"ok": False, "error": f"{type(e).__name__}: {e}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
            self._write(rec)
            raise
        rec.update(box)
        rec.setdefault("ok", True)
        rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        self._write(rec)

    def event(self, name: str, **fields) -> None:
        self._write({"type": "event", "run_id": self.run_id, "event": name, **fields})

    def close(self) -> None:
        self._write({"type": "run_end", "run_id": self.run_id})
        self._f.close()


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def summarize(records: list[dict]) -> dict:
    """단계별 지연 분위수·실패율·토큰 합계.

    p95를 같이 보는 이유: LLM 단계는 평균이 멀쩡해도 꼬리가 길다. 평균만 보면
    '가끔 20초 걸리는 단계'가 안 보인다.
    """
    steps: dict[str, dict] = {}
    for r in records:
        if r.get("type") != "step":
            continue
        s = steps.setdefault(r["step"], {"n": 0, "n_failed": 0, "latency_ms": [],
                                         "prompt_tokens": 0, "completion_tokens": 0})
        s["n"] += 1
        s["n_failed"] += 0 if r.get("ok", True) else 1
        s["latency_ms"].append(r.get("latency_ms", 0.0))
        s["prompt_tokens"] += r.get("prompt_tokens", 0) or 0
        s["completion_tokens"] += r.get("completion_tokens", 0) or 0

    out = {}
    for name, s in steps.items():
        lat = np.array(s["latency_ms"], dtype=float)
        out[name] = {
            "n": s["n"], "n_failed": s["n_failed"],
            "fail_rate": round(s["n_failed"] / s["n"], 4) if s["n"] else 0.0,
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
            "latency_ms_max": round(float(lat.max()), 1),
            "prompt_tokens": s["prompt_tokens"],
            "completion_tokens": s["completion_tokens"],
        }
    return out
