"""레벨별 발주 결정 A/B — 바닥(간헐) vs store_dept vs store vs total.

질문: demand-forecast의 예측 지표는 집계 레벨에서 Chronos 압승으로 뒤집혔다.
결정 품질에서도 같은 역전이 일어나는가.

비용의 절대 크기는 레벨마다 수요 규모가 달라 비교할 수 없다. 그래서 레벨 안에서
**대조군(fixed_qty) 대비 상대 비용**과 **승자**만 읽는다.

사용: python src/run_levels.py [--n-series 500]
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np

from config import (EVAL_DIR, HOLDING_COST, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS,
                    STOCKOUT_COST, critical_ratio_multiperiod)
from levels import LEVEL_NAMES, load_or_build, zero_share
from run_sim import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--observe", choices=["demand", "sales"], default="demand")
    ap.add_argument("--out", default="results_levels.json")
    args = ap.parse_args()

    import forecasts
    from data import load_sample

    h, p = HOLDING_COST, STOCKOUT_COST
    cover = LEAD_TIME + REVIEW_PERIOD
    sl = critical_ratio_multiperiod(h, p, cover)
    print(f"[levels] h={h} p={p} → 목표 SL {sl:.0%} | L={LEAD_TIME} R={REVIEW_PERIOD} "
          f"| {SIM_DAYS}일")

    bottom, _ = load_sample(args.n_series)
    agg = load_or_build()
    datasets = [(f"bottom({len(bottom)})", str(args.n_series), bottom)]
    for name in LEVEL_NAMES:
        keys, targets = agg[name]
        datasets.append((f"{name}({len(targets)})", f"{name}{len(targets)}", targets))

    results = {}
    for label, tag, targets in datasets:
        fc = forecasts.load_or_build(targets, tag)
        summary, per_policy = evaluate(targets, fc, holding=h, stockout=p,
                                       observe=args.observe, raw=True)
        base = summary["fixed_qty"]["total_cost"]
        ranked = sorted(((k, v) for k, v in summary.items() if k != "oracle"),
                        key=lambda kv: kv[1]["total_cost"])

        # 평균 우위가 시리즈 단위 우위인지 페어드로 확인한다. 표본이 10~70개인
        # 집계 레벨에서는 평균 몇 %p 차이가 시리즈별로는 갈릴 수 있다.
        first, second = ranked[0][0], ranked[1][0]
        a = np.array([r["total_cost"] for r in per_policy[first]])
        b = np.array([r["total_cost"] for r in per_policy[second]])
        wins = int((a < b).sum())

        results[label] = {
            "n_series": len(targets),
            "zero_share": round(zero_share(targets), 4),
            "winner_excl_oracle": first,
            "paired_vs_runner_up": {"runner_up": second, "wins": wins,
                                    "n": len(targets)},
            "summary": summary,
        }
        print(f"\n[{label}] 0 비율 {zero_share(targets):.1%} | 대조군 대비 상대 비용")
        for name, s in ranked:
            print(f"    {name:<16}{s['total_cost'] / base - 1:>+8.1%}"
                  f"   fill(가중) {s['fill_rate_weighted']:.3f}"
                  f"   평균재고 {s['avg_on_hand']:>10.1f}")
        print(f"    → 승자: {first} | 2위 {second} 대비 시리즈 단위 "
              f"{wins}/{len(targets)}승")

    print(f"\n{'레벨':<16}{'0비율':>8}{'승자':>18}{'2위 대비 페어드':>18}")
    for label, r in results.items():
        pr = r["paired_vs_runner_up"]
        print(f"{label:<16}{r['zero_share']:>8.1%}{r['winner_excl_oracle']:>18}"
              f"{pr['wins']:>10}/{pr['n']:<8}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sim_days": SIM_DAYS, "lead_time": LEAD_TIME,
                "review_period": REVIEW_PERIOD, "cover": cover,
                "holding_cost": h, "stockout_cost": p, "target_service_level": sl,
                "observe": args.observe,
                "note": "레벨 간 절대 비용은 수요 규모가 달라 비교 불가 — 대조군 대비 상대값만 읽을 것"},
        "levels": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[levels] 저장: {out}")


if __name__ == "__main__":
    main()
