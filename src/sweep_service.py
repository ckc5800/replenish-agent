"""정책이 겨눠야 할 목표 서비스 수준을 실측으로 찾는다.

배경: 교과서적인 뉴스벤더 임계비는 목표 서비스 수준을 p/(p+h)로 준다. 그런데 이 설정은
단일 기간이 아니다 — **보유비 h는 재고가 팔릴 때까지 매일 붙고, 품절비 p는 결품 1단위당
한 번 붙는다.** 재고 한 단위를 더 쌓으면 비용이 h가 아니라 (팔릴 때까지의 일수)×h만큼
나가므로, 임계비를 그대로 쓰면 과대 재고가 될 수 있다.

이 스크립트는 ma28 base-stock의 목표 서비스 수준만 격자로 흔들어 비용 최소점을 찾고,
그 값을 임계비가 시사하는 값과 대조한다. 추론이 아니라 측정으로 답을 낸다.

사용: python src/sweep_service.py [--n-series 500]
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np

import policies as P
from config import (EVAL_DIR, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS, critical_ratio,
                    critical_ratio_multiperiod)
from sim import aggregate, simulate

HOLDING = 1.0
# cover=14 기준. 14 이하에서는 '쌓지 않는 것'이 최적이라 격자 하단에 붙는다 —
# 그 구간을 일부러 남겨 두어 퇴화하는 지점을 보이게 한다.
STOCKOUT_COSTS = [9.0, 28.0, 70.0, 126.0, 280.0, 1260.0]
# 격자는 아래로 넉넉히 연다. 최저점이 경계에 붙으면 그 값은 "최적"이 아니라
# "격자가 짧았다"는 신호라서, 목표 SL<0.5(= 평균보다 얇게 쌓는 구간)까지 포함한다.
SL_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]


def cost_at(targets: list[np.ndarray], target_sl: float, p: float,
            observe: str) -> dict:
    order_fn = P.base_stock(P.ma_level(z=P.z_for(target_sl)))
    results = []
    for y in targets:
        sim_start = len(y) - SIM_DAYS
        results.append(simulate(y[:sim_start], y[sim_start:], order_fn,
                                lead_time=LEAD_TIME, review_period=REVIEW_PERIOD,
                                holding_cost=HOLDING, stockout_cost=p,
                                observe=observe))
    return aggregate(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--observe", choices=["demand", "sales"], default="demand")
    ap.add_argument("--out", default="results_service_sweep.json")
    args = ap.parse_args()

    from data import load_sample

    targets, _ = load_sample(args.n_series)
    print(f"[service] {len(targets)}개 시리즈 | ma28 base-stock의 목표 SL만 격자 탐색 "
          f"| h={HOLDING}, p={STOCKOUT_COSTS}")

    cover = LEAD_TIME + REVIEW_PERIOD
    rows = []
    for p in STOCKOUT_COSTS:
        implied = critical_ratio(HOLDING, p)
        implied_mp = critical_ratio_multiperiod(HOLDING, p, cover)
        costs = {sl: cost_at(targets, sl, p, args.observe) for sl in SL_GRID}
        best_sl = min(costs, key=lambda sl: costs[sl]["total_cost"])
        rows.append({
            "stockout_cost": p,
            "newsvendor_service_level": implied,
            "multiperiod_service_level": implied_mp,
            "empirical_best_service_level": best_sl,
            "at_grid_boundary": best_sl in (SL_GRID[0], SL_GRID[-1]),
            "grid": {str(sl): {"total_cost": c["total_cost"],
                               "fill_rate_weighted": c["fill_rate_weighted"],
                               "avg_on_hand": c["avg_on_hand"]}
                     for sl, c in costs.items()},
        })
        print(f"\n  p={p:.0f} (단일기간 임계비 {implied:.0%} / 다기간 임계비 {implied_mp:.0%})")
        for sl in SL_GRID:
            c = costs[sl]
            mark = " ←실측 최저" if sl == best_sl else ""
            print(f"    목표 {sl:>4.0%} | 총비용 {c['total_cost']:>11,.0f} | "
                  f"실제 fill {c['fill_rate_weighted']:.3f} | "
                  f"평균재고 {c['avg_on_hand']:>6.2f}{mark}")

    print(f"\n[service] 요약 — 두 공식 vs 실측 (cover={cover}일)")
    print(f"{'p':>7}{'단일기간':>10}{'다기간':>10}{'실측':>8}   비고")
    for r in rows:
        note = "격자 경계 — 최적이 더 바깥일 수 있음" if r["at_grid_boundary"] else ""
        print(f"{r['stockout_cost']:>7.0f}{r['newsvendor_service_level']:>10.0%}"
              f"{r['multiperiod_service_level']:>10.0%}"
              f"{r['empirical_best_service_level']:>8.0%}   {note}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_series": len(targets), "sim_days": SIM_DAYS,
                "lead_time": LEAD_TIME, "review_period": REVIEW_PERIOD,
                "holding_cost": HOLDING, "sl_grid": SL_GRID,
                "observe": args.observe},
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[service] 저장: {out}")


if __name__ == "__main__":
    main()
