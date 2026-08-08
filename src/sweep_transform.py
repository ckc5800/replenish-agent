"""각 정책군을 '최적 튜닝했을 때'로 공정 비교한다.

동기(반론 봉쇄): 기본 설정 비교에서 ma28이 Chronos 기반 정책을 이겼지만, 그것만으로는
"Chronos가 나쁜 게 아니라 예측을 발주량으로 바꾸는 변환을 잘못 고른 것"이라는 반론이
그대로 선다. 그래서 정책군마다 조준 파라미터를 격자로 흔들어 **각 군의 최선**을 구하고,
그 최선끼리 비교한다.

- ma28 / chronos_normal: 목표 서비스 수준(안전재고 z)을 흔든다
- chronos_comono: 목표 재고로 삼을 분위수 수준을 흔든다 (bolt 격자 0.1~0.9)

각 군의 최선은 같은 데이터로 고른 값이라 낙관 편향이 있다(홀드아웃 튜닝이 아니다).
따라서 이 표는 '누가 이겼나'가 아니라 '최선끼리 붙여도 결론이 유지되나'를 보는 용도다.

사용: python src/sweep_transform.py [--n-series 500]
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np

import policies as P
from config import (EVAL_DIR, HOLDING_COST, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS,
                    STOCKOUT_COST, critical_ratio_multiperiod)
from run_sim import chronos_levels, quantile_at
from sim import aggregate, simulate

SL_GRID = [0.10, 0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98]
Q_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def run_policy(targets, order_fn_for, holding, stockout, observe="demand") -> dict:
    """order_fn_for(series_idx, demand) -> OrderFn 을 받아 전 시리즈를 돌린다."""
    results = []
    for i, y in enumerate(targets):
        sim_start = len(y) - SIM_DAYS
        history, demand = y[:sim_start], y[sim_start:]
        results.append(simulate(history, demand, order_fn_for(i, demand),
                                lead_time=LEAD_TIME, review_period=REVIEW_PERIOD,
                                holding_cost=holding, stockout_cost=stockout,
                                observe=observe))
    return aggregate(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--holding-cost", type=float, default=HOLDING_COST)
    ap.add_argument("--stockout-cost", type=float, default=STOCKOUT_COST)
    ap.add_argument("--observe", choices=["demand", "sales"], default="demand")
    ap.add_argument("--out", default="results_transform_sweep.json")
    args = ap.parse_args()

    import forecasts
    from data import load_sample

    targets, _ = load_sample(args.n_series)
    fc = forecasts.load_or_build(targets, str(args.n_series))
    cover = LEAD_TIME + REVIEW_PERIOD
    h, p = args.holding_cost, args.stockout_cost
    target_sl = critical_ratio_multiperiod(h, p, cover)

    print(f"[transform] {len(targets)}개 시리즈 | h={h} p={p} → 목표 SL {target_sl:.0%} "
          f"| 각 정책군의 조준 파라미터를 격자 탐색")

    families: dict[str, dict] = {}

    # --- ma28: 목표 서비스 수준 격자 ---
    grid = {}
    for sl in SL_GRID:
        order = P.base_stock(P.ma_level(z=P.z_for(sl)))
        grid[sl] = run_policy(targets, lambda i, d, o=order: o, h, p, args.observe)
    families["ma28"] = {"aim": "target_service_level", "grid": grid}

    # --- chronos_normal: 목표 서비스 수준 격자 (σ는 q90−q10에서 역산) ---
    grid = {}
    for sl in SL_GRID:
        def make(i, d, sl=sl):
            return P.base_stock(P.table_level(chronos_levels(fc, i, sl)["chronos_normal"]))
        grid[sl] = run_policy(targets, make, h, p, args.observe)
    families["chronos_normal"] = {"aim": "target_service_level", "grid": grid}

    # --- chronos_comono: 목표 분위수 격자 ---
    grid = {}
    for q in Q_GRID:
        def make(i, d, q=q):
            levels = quantile_at(fc["quantiles"][i], fc["qlevels"], q).sum(axis=1)
            return P.base_stock(P.table_level(levels))
        grid[q] = run_policy(targets, make, h, p, args.observe)
    families["chronos_comono"] = {"aim": "target_quantile", "grid": grid}

    print(f"\n{'정책군':<18}{'최적 조준':>10}{'최저 총비용':>14}{'fill(가중)':>11}"
          f"{'평균재고':>10}   격자경계")
    rows = {}
    for name, fam in families.items():
        g = fam["grid"]
        best = min(g, key=lambda k: g[k]["total_cost"])
        keys = list(g)
        at_edge = best in (keys[0], keys[-1])
        rows[name] = {"aim": fam["aim"], "best_aim": best,
                      "at_grid_boundary": at_edge,
                      "best": g[best],
                      "grid": {str(k): {"total_cost": v["total_cost"],
                                        "fill_rate_weighted": v["fill_rate_weighted"],
                                        "avg_on_hand": v["avg_on_hand"]}
                               for k, v in g.items()}}
        print(f"{name:<18}{best:>10.0%}{g[best]['total_cost']:>14,.0f}"
              f"{g[best]['fill_rate_weighted']:>11.3f}{g[best]['avg_on_hand']:>10.2f}"
              f"   {'예' if at_edge else '아니오'}")

    winner = min(rows, key=lambda k: rows[k]["best"]["total_cost"])
    margin = {k: rows[k]["best"]["total_cost"] / rows[winner]["best"]["total_cost"] - 1
              for k in rows if k != winner}
    print(f"\n  최선끼리 비교한 승자: {winner}")
    for k, m in sorted(margin.items(), key=lambda kv: kv[1]):
        print(f"    {k}는 {m:+.1%}")
    print("  * 각 군의 최적 조준은 평가 데이터에서 고른 값이라 낙관 편향이 있다 "
          "(홀드아웃 튜닝 아님)")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_series": len(targets), "sim_days": SIM_DAYS, "cover": cover,
                "holding_cost": h, "stockout_cost": p, "target_service_level": target_sl,
                "observe": args.observe, "sl_grid": SL_GRID, "q_grid": Q_GRID,
                "note": "각 정책군의 최적 조준은 평가 데이터에서 선택 — 낙관 편향 있음"},
        "families": rows, "winner": winner,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[transform] 저장: {out}")


if __name__ == "__main__":
    main()
