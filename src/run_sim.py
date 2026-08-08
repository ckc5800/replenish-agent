"""정책 A/B — 같은 수요·같은 공급 조건에서 발주 규칙만 바꿔 결과를 잰다.

이 프로젝트의 질문: **예측 정확도가 좋은 발주 결정을 보장하는가.**
demand-forecast에서 Chronos는 바닥 레벨 RMSSE로 ma28에 졌다(0.777 vs 0.741).
같은 표본 위에서 비용·서비스 수준으로 다시 재면 판정이 유지되는지 본다.

사용: python src/run_sim.py [--n-series 500] [--observe demand|sales] [--no-chronos]
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np

import policies as P
from config import (EVAL_DIR, HOLDING_COST, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS,
                    STOCKOUT_COST, critical_ratio, critical_ratio_multiperiod)
from sim import aggregate, simulate

# q10↔q90 폭을 표준편차로 환산할 때 쓰는 상수 (정규분포에서 q90 = μ + 1.2816σ)
Z90 = 1.2815515655446004


def quantile_at(q: np.ndarray, qlevels: np.ndarray, level: float) -> np.ndarray:
    """마지막 축이 분위수 격자인 배열에서 임의 수준의 분위수를 선형 보간으로 뽑는다."""
    idx = int(np.searchsorted(qlevels, level))
    if idx == 0:
        return q[..., 0]
    if idx >= len(qlevels):
        return q[..., -1]
    lo, hi = float(qlevels[idx - 1]), float(qlevels[idx])
    w = (level - lo) / (hi - lo)
    return q[..., idx - 1] * (1 - w) + q[..., idx] * w


def chronos_levels(fc: dict, series_idx: int, service_level: float) -> dict:
    """Chronos 예측을 목표 재고 S로 바꾸는 두 가지 방식.

    보호 구간 전체 수요의 분위수가 필요한데 모델은 **일별** 분위수만 준다. 일별 분위수를
    합치는 방법에 따라 답이 달라지고, 두 방식이 진실을 양쪽에서 감싼다:

    - comono: 일별 분위수를 그대로 합산. 날짜 간 오차가 완전히 같이 움직인다는 가정
      (comonotonic)이라 폭을 **과대**평가한다 → 재고가 두꺼워지는 쪽.
    - normal: 일별 (q90−q10)에서 σ를 역산해 √합으로 합치고 평균 예측에 더한다. 날짜 간
      독립 가정이라 폭을 **과소**평가한다 → 재고가 얇아지는 쪽.

    어느 쪽이 맞는지는 데이터가 정한다. 둘 다 돌려서 격차를 기록한다.
    """
    q = fc["quantiles"][series_idx]        # (n_reviews, cover, n_q)
    mean = fc["mean"][series_idx]          # (n_reviews, cover)
    qlevels = fc["qlevels"]

    comono = quantile_at(q, qlevels, service_level).sum(axis=1)

    sd_daily = (quantile_at(q, qlevels, 0.9) - quantile_at(q, qlevels, 0.1)) / (2 * Z90)
    sd_cover = np.sqrt((sd_daily ** 2).sum(axis=1))
    normal = mean.sum(axis=1) + P.z_for(service_level) * sd_cover

    return {"chronos_comono": comono, "chronos_normal": np.clip(normal, 0, None)}


def evaluate(targets: list[np.ndarray], fc: dict | None, *, holding: float,
             stockout: float, observe: str = "demand", raw: bool = False):
    """모든 정책을 같은 표본·같은 공급 조건에서 돌려 정책별 집계를 돌려준다.

    비용 파라미터를 인자로 받는 이유: h와 p의 비율이 목표 서비스 수준을 정하고,
    그 목표가 정책 순위를 바꾼다. 한 조합의 결과만 보고하면 결론이 자의적이 된다
    (sweep_cost.py가 이 함수를 비율별로 반복 호출한다).

    raw=True면 (집계, 시리즈별 원자료)를 함께 돌려준다 — 평균 우위가 시리즈 단위
    우위인지 페어드로 확인할 때 필요하다(표본이 작으면 평균만으로 단정할 수 없다).
    """
    cover = LEAD_TIME + REVIEW_PERIOD
    # 단일기간 임계비가 아니라 보호 구간을 반영한 다기간 임계비를 목표로 삼는다.
    # 근거는 sweep_service.py의 격자 실측 — 단일기간 공식은 전 구간에서 97~100%에
    # 붙어 버려 목표로 쓸 수 없었고, 다기간 공식은 실측 최저점을 ±5%p로 따라갔다.
    sl = critical_ratio_multiperiod(holding, stockout, cover)
    per_policy: dict[str, list[dict]] = {}
    for i, y in enumerate(targets):
        sim_start = len(y) - SIM_DAYS
        history, demand = y[:sim_start], y[sim_start:]
        for name, order_fn in build_policies(demand, fc, i, sl, cover).items():
            r = simulate(history, demand, order_fn,
                         lead_time=LEAD_TIME, review_period=REVIEW_PERIOD,
                         holding_cost=holding, stockout_cost=stockout,
                         observe=observe)
            per_policy.setdefault(name, []).append(r)
    summary = {name: aggregate(rs) for name, rs in per_policy.items()}
    return (summary, per_policy) if raw else summary


def print_table(summary: dict) -> None:
    base = summary["fixed_qty"]["total_cost"]
    best = min(summary.values(), key=lambda s: s["total_cost"])["total_cost"]
    print(f"\n{'정책':<16}{'총비용':>12}{'대조군대비':>10}{'fill(가중)':>11}"
          f"{'fill(단순)':>11}{'평균재고':>10}{'품절일':>8}")
    for name, s in sorted(summary.items(), key=lambda kv: kv[1]["total_cost"]):
        mark = " ←최저" if s["total_cost"] == best else ""
        print(f"{name:<16}{s['total_cost']:>12,.0f}"
              f"{(s['total_cost'] / base - 1) * 100:>9.1f}%"
              f"{s['fill_rate_weighted']:>11.3f}{s['fill_rate_macro']:>11.3f}"
              f"{s['avg_on_hand']:>10.2f}{s['stockout_day_rate']:>8.1f}{mark}")


def build_policies(demand: np.ndarray, fc: dict | None, series_idx: int,
                   service_level: float, cover: int) -> dict:
    z = P.z_for(service_level)
    out = {
        "fixed_qty": P.fixed_qty(REVIEW_PERIOD),
        "ma28_nosafety": P.base_stock(P.ma_level(z=0.0)),
        "ma28": P.base_stock(P.ma_level(z=z)),
        "oracle": P.base_stock(P.table_level(
            P.oracle_levels(demand, REVIEW_PERIOD, cover))),
    }
    if fc is not None:
        for name, levels in chronos_levels(fc, series_idx, service_level).items():
            out[name] = P.base_stock(P.table_level(levels))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--observe", choices=["demand", "sales"], default="demand")
    ap.add_argument("--no-chronos", action="store_true",
                    help="torch/chronos 없이 통계 정책만 (CI용)")
    ap.add_argument("--holding-cost", type=float, default=HOLDING_COST)
    ap.add_argument("--stockout-cost", type=float, default=STOCKOUT_COST)
    ap.add_argument("--out", default="results_policies.json")
    args = ap.parse_args()

    from data import load_sample

    targets, _ = load_sample(args.n_series)
    cover = LEAD_TIME + REVIEW_PERIOD
    sl = critical_ratio_multiperiod(args.holding_cost, args.stockout_cost, cover)
    sl_single = critical_ratio(args.holding_cost, args.stockout_cost)

    fc = None
    fc_meta = None
    if not args.no_chronos:
        import forecasts

        fc = forecasts.load_or_build(targets, str(args.n_series))
        fc_meta = {"model": forecasts.MODEL_ID, "context_len": forecasts.CONTEXT_LEN,
                   "qlevels": list(map(float, fc["qlevels"]))}

    print(f"[sim] {len(targets)}개 시리즈 | L={LEAD_TIME} R={REVIEW_PERIOD} "
          f"cover={cover}일 | {SIM_DAYS}일 구간 | h={args.holding_cost} "
          f"p={args.stockout_cost} → 목표 서비스 수준 {sl:.0%} "
          f"(단일기간 임계비였다면 {sl_single:.0%}) | observe={args.observe}")

    summary = evaluate(targets, fc, holding=args.holding_cost,
                       stockout=args.stockout_cost, observe=args.observe)
    print_table(summary)

    zero_demand = summary["fixed_qty"]["n_series_zero_demand"]
    if zero_demand:
        print(f"\n  * 구간 내 수요가 0인 시리즈 {zero_demand}개는 fill rate 정의 불가 "
              f"→ 단순 평균에서 제외(가중 평균에는 영향 없음)")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_series": len(targets), "sim_days": SIM_DAYS,
            "lead_time": LEAD_TIME, "review_period": REVIEW_PERIOD, "cover": cover,
            "holding_cost": args.holding_cost, "stockout_cost": args.stockout_cost,
            "service_level": sl, "service_level_single_period": sl_single,
            "observe": args.observe,
            "chronos": fc_meta,
        },
        "baseline_policy": "fixed_qty",
        "summary": summary,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[sim] 저장: {out}")


if __name__ == "__main__":
    main()
