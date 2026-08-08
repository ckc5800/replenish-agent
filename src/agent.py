"""발주 판단 에이전트 — 예외 선별 → 수량 계산 → 근거 리포트 → 숫자 검증 게이트.

설계 원칙 하나: **숫자는 결정론적 도구가 계산하고, LLM은 서술만 한다.**
그 원칙이 실제로 값어치가 있는지를 A/B로 잰다.

- arm A (tool_math): 도구가 목표 재고와 발주량을 계산하고, LLM은 그 숫자를 인용해
  현업이 읽을 리포트를 쓴다. 측정 대상 = 리포트에 등장한 숫자 중 도구 출력으로
  뒷받침되는 비율(근거율).
- arm B (llm_math): 같은 원자료를 주되 계산까지 LLM에 맡긴다. 측정 대상 = 도구가
  계산한 정답 대비 발주량 오차.

두 팔의 프롬프트는 같은 사실을 담고 역할만 다르다. 계산을 맡겼을 때 무엇이 무너지는지가
이 실험의 결과다.

LLM은 Ollama 로컬 서버(OpenAI 호환 아님, /api/chat)를 stdlib만으로 호출한다 —
의존성을 늘리지 않으려는 선택이며, 실패 시 원인을 트레이스에 남긴다.
"""
import json
import re
import urllib.error
import urllib.request

import numpy as np

import policies as P
from config import LEAD_TIME, REVIEW_PERIOD, SIM_DAYS
from sim import simulate

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b"
MA_WINDOW = 28


# ---------------------------------------------------------------- 도구 (결정론)

def collect_snapshots(targets, meta, fc, service_level: float,
                      holding: float, stockout: float) -> list[dict]:
    """각 SKU의 **마지막 발주 시점** 상태를 시뮬레이터에서 그대로 받아온다.

    에이전트가 별도 경로로 재고를 다시 계산하면 시뮬레이션과 다른 세계를 보게 된다.
    on_review 훅으로 같은 스냅샷을 쓰게 강제한다.
    """
    cover = LEAD_TIME + REVIEW_PERIOD
    snaps = []
    for i, y in enumerate(targets):
        sim_start = len(y) - SIM_DAYS
        history, demand = y[:sim_start], y[sim_start:]
        last: dict = {}

        def on_review(ctx, q, last=last):
            recent = ctx.observed[-MA_WINDOW:]
            last.clear()
            last.update({
                "t": ctx.t, "review_idx": ctx.review_idx,
                "on_hand": round(float(ctx.on_hand), 2),
                "on_order": round(float(ctx.inventory_position - ctx.on_hand), 2),
                "inventory_position": round(float(ctx.inventory_position), 2),
                "recent_mean": round(float(recent.mean()), 3),
                "recent_std": round(float(recent.std(ddof=0)), 3),
                "order_qty": round(float(q), 2),
            })

        order_fn = P.base_stock(P.ma_level(z=P.z_for(service_level)))
        simulate(history, demand, order_fn, lead_time=LEAD_TIME,
                 review_period=REVIEW_PERIOD, holding_cost=holding,
                 stockout_cost=stockout, on_review=on_review)

        k = last["review_idx"]
        snap = {"sku": str(meta["id"][i]) if meta is not None else f"series_{i}",
                "series_idx": i, "cover": cover,
                "lead_time": LEAD_TIME, "review_period": REVIEW_PERIOD, **last}
        # 목표 재고는 정책이 쓴 값을 그대로 재계산해 리포트 사실과 일치시킨다
        snap["target_stock"] = round(
            snap["recent_mean"] * cover
            + P.z_for(service_level) * snap["recent_std"] * np.sqrt(cover), 2)
        if fc is not None:
            snap["forecast_cover_mean"] = round(float(fc["mean"][i, k].sum()), 2)
            q90 = fc["quantiles"][i, k, :, -1]
            snap["forecast_cover_q90"] = round(float(q90.sum()), 2)
        snaps.append(snap)
    return snaps


def exception_score(snap: dict) -> dict:
    """전수 검토 대신 예외만 올리기 위한 점수.

    두 방향을 따로 점수화한다 — 목표 대비 재고가 모자란 정도(품절 위험)와
    남는 정도(과재고). 한쪽으로 합치면 서로 상쇄돼 '아무 일 없음'처럼 보인다.
    """
    target = max(snap["target_stock"], 1e-9)
    gap = snap["target_stock"] - snap["inventory_position"]
    return {
        "shortage_ratio": round(max(0.0, gap) / target, 4),
        "excess_ratio": round(max(0.0, -gap) / target, 4),
        "score": round(max(0.0, gap) / target, 4),   # 선별은 품절 위험 우선
    }


def select_exceptions(snaps: list[dict], top_n: int) -> list[dict]:
    """품절 위험과 과재고를 절반씩 올린다.

    품절 위험만으로 뽑으면 상위가 전부 '재고 0'인 동일 구조로 채워져(간헐 수요라
    동점이 많다) 표본이 한쪽으로 쏠린다. 담당자가 실제로 봐야 하는 예외도 양방향이다.
    """
    scored = [{**s, **exception_score(s)} for s in snaps]
    n_short = (top_n + 1) // 2
    by_short = sorted(scored, key=lambda s: s["shortage_ratio"], reverse=True)
    picked = {id(s): s for s in by_short[:n_short]}
    by_excess = sorted(scored, key=lambda s: s["excess_ratio"], reverse=True)
    for s in by_excess:
        if len(picked) >= top_n:
            break
        picked.setdefault(id(s), s)
    out = list(picked.values())
    out.sort(key=lambda s: s["score"], reverse=True)
    return out


def tool_facts(snap: dict) -> dict:
    """리포트가 인용해도 되는 사실의 전체 집합 — 검증 게이트의 정답지이기도 하다."""
    keys = ["on_hand", "on_order", "inventory_position", "target_stock", "order_qty",
            "recent_mean", "recent_std", "cover", "lead_time", "review_period",
            "forecast_cover_mean", "forecast_cover_q90", "shortage_ratio",
            "excess_ratio"]
    return {k: snap[k] for k in keys if k in snap}


# ---------------------------------------------------------------- 숫자 검증 게이트

# 숫자 인용 추출. 이 정규식은 두 번 틀렸고, 두 번 다 지표를 잘못된 방향으로 움직였다:
#  ① 후행 조건을 (?![\w])로 두면 한국어 단위가 숫자에 바로 붙을 때("27.39개")
#     '개'가 \w로 잡혀 백트래킹으로 소수부가 잘리고 27만 남는다 → 근거 있는 숫자를
#     미근거로 집계(근거율 16.7%로 과소 측정).
#  ② 정수부를 \d{1,3}(?:,\d{3})*로 두면 콤마 없는 4자리 이상("1234.5")이 아예
#     매치되지 않아 검사 대상에서 통째로 빠진다 → 근거 없는 숫자가 세어지지 않아
#     근거율이 과대 측정. 콤마 있는 케이스만 테스트해서 오래 숨어 있었다.
# \d+로 시작하면 "1234"와 "1,234"를 모두 잡는다.
NUM_RE = re.compile(r"(?<![\w.,])\d+(?:,\d{3})*(?:\.\d+)?(?!\d)")
LIST_MARKER_RE = re.compile(r"^\s*\d+\s*[.)]\s", re.MULTILINE)


def extract_numbers(text: str) -> list[float]:
    """리포트에서 인용된 수치를 뽑는다. 목록 번호('1. ')는 사실 인용이 아니라 제외."""
    cleaned = LIST_MARKER_RE.sub("", text)
    out = []
    for m in NUM_RE.finditer(cleaned):
        try:
            out.append(float(m.group().replace(",", "")))
        except ValueError:
            continue
    return out


def verify_numbers(text: str, facts: dict, rel_tol: float = 0.001,
                   abs_tol: float = 0.005) -> dict:
    """리포트의 숫자가 도구 출력으로 뒷받침되는지 대조한다.

    허용 오차는 반올림 표기를 흡수하되 틀린 값은 흡수하지 않을 만큼만 둔다. 처음에는
    감으로 (0.5%, 0.05)를 썼는데, gate_eval.py의 변이 주입으로 재보니 **절대 허용이
    실제 구속조건**이었다(이 데이터의 사실값이 대부분 0~100이라). 실측 근거:

        rel_tol  abs_tol   검출률   정상 인용 오탐
         0.005    0.05     80.1%       2/68
         0.001    0.005    95.2%       2/68   ← 채택
         0.001    0.001    97.3%       2/68   (반올림 인용 0.571→"0.57"이 깨짐)

    조이는 쪽이 오탐을 전혀 늘리지 않으므로 느슨하게 둘 이유가 없었다. 더 조이면
    검출률이 조금 더 오르지만 세 자리 사실을 두 자리로 인용하는 정상 서술이 걸린다.

    남는 한계: 흔든 값이 **다른** 사실의 허용 범위에 얹히면 잡지 못한다(놓친 12건 중
    5건). 게이트가 "이 숫자가 사실 목록에 있는가"만 보고 "이 주장에 맞는 사실인가"는
    보지 않기 때문이고, 허용 오차로는 고칠 수 없다.

    근거 없는 숫자는 개수만 세지 않고 값 자체를 남겨 사후에 사람이 확인할 수 있게 한다.
    """
    allowed = [float(v) for v in facts.values()]
    # 비율 사실은 리포트에서 백분율로 쓰이는 게 자연스럽다("부족 비율 1.0" → "100%").
    # 이 표기를 허용하지 않으면 정상 서술이 미근거로 잡힌다 — 실제로 초기 측정에서
    # 오탐 1건이 이 경로로 나왔다.
    allowed += [float(v) * 100 for k, v in facts.items() if k.endswith("_ratio")]
    found = extract_numbers(text)
    unmatched = []
    for x in found:
        if not any(abs(x - a) <= max(abs_tol, rel_tol * abs(a)) for a in allowed):
            unmatched.append(x)
    n = len(found)
    return {"n_numbers": n, "n_unmatched": len(unmatched),
            "grounded_rate": round((n - len(unmatched)) / n, 4) if n else None,
            "unmatched": unmatched[:10]}


# ---------------------------------------------------------------- LLM

class OllamaError(RuntimeError):
    pass


def chat(messages: list[dict], model: str = DEFAULT_MODEL,
         timeout: float = 120.0, temperature: float = 0.0) -> dict:
    """Ollama /api/chat 단발 호출. 토큰 수까지 돌려줘 트레이스에 남긴다."""
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": temperature}}
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise OllamaError(f"Ollama 호출 실패 ({OLLAMA_URL}): {e}") from e
    return {"text": body.get("message", {}).get("content", ""),
            "prompt_tokens": body.get("prompt_eval_count", 0),
            "completion_tokens": body.get("eval_count", 0)}


SYSTEM_A = (
    "너는 공급망 담당자를 돕는 발주 보조자다. 아래 '확정 수치'만 사용해 한국어 발주 "
    "제안을 3~4문장으로 쓴다. 확정 수치에 없는 숫자는 절대 만들어 쓰지 않는다. "
    "계산을 새로 하지 말고 주어진 값을 인용만 한다."
)

SYSTEM_B = (
    "너는 공급망 담당자를 돕는 발주 보조자다. 아래 자료로 목표 재고와 발주 수량을 "
    "직접 계산하고, 한국어 발주 제안을 3~4문장으로 쓴다. 마지막 줄에 반드시 "
    "'발주수량: <숫자>' 형식으로 결론을 적는다."
)

# 결론 줄에서 발주량을 읽는다. 라벨과 숫자 사이에 마크다운 강조나 조사가 끼어도
# 잡아야 하고("**발주수량**: 52"), 중간 계산에도 같은 라벨이 나오므로 **마지막** 매치를
# 답으로 본다(프롬프트가 마지막 줄에 결론을 쓰라고 지시한다). 초기 구현은 둘 다
# 놓쳐서 LLM의 계산 오차를 과대 측정하고 파서 실패를 LLM 탓으로 돌렸다.
ORDER_QTY_RE = re.compile(r"발주\s*수량[^\d\n]{0,12}?(\d+(?:,\d{3})*(?:\.\d+)?)")


def prompt_a(snap: dict) -> list[dict]:
    facts = tool_facts(snap)
    lines = [f"SKU: {snap['sku']}", "확정 수치 (도구 계산):"]
    lines += [f"- {k} = {v}" for k, v in facts.items()]
    return [{"role": "system", "content": SYSTEM_A},
            {"role": "user", "content": "\n".join(lines)}]


def prompt_b(snap: dict, service_level: float) -> list[dict]:
    """arm A와 같은 사실을 주되 결론(target_stock, order_qty)은 뺀다."""
    hide = {"target_stock", "order_qty", "shortage_ratio", "excess_ratio"}
    facts = {k: v for k, v in tool_facts(snap).items() if k not in hide}
    lines = [f"SKU: {snap['sku']}", "자료:"]
    lines += [f"- {k} = {v}" for k, v in facts.items()]
    lines.append(f"- 목표 서비스 수준 = {service_level:.2f}")
    lines.append("목표 재고 = 최근 평균일수요 × cover + z(목표 서비스 수준) × "
                 "표준편차 × √cover, 발주수량 = max(0, 목표 재고 − 재고 포지션)")
    return [{"role": "system", "content": SYSTEM_B},
            {"role": "user", "content": "\n".join(lines)}]


def parse_order_qty(text: str) -> float | None:
    matches = list(ORDER_QTY_RE.finditer(text))
    if not matches:
        return None
    try:
        return float(matches[-1].group(1).replace(",", ""))
    except ValueError:
        return None
