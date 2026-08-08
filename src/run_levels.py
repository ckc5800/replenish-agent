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
from math import comb

import numpy as np

from config import (EVAL_DIR, HOLDING_COST, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS,
                    STOCKOUT_COST, critical_ratio_multiperiod)
from levels import LEVEL_NAMES, load_or_build, zero_share
from run_sim import evaluate


def sign_test(wins: int, n: int) -> float:
    """부호 검정의 정확 양측 p값 — 동전 던지기와 구분되는지를 수로 답한다.

    "40/70이면 애매하다"는 인상이 아니라 값으로 말해야 한다. 정규 근사 대신 이항
    분포를 그대로 합산한다(표본이 10~70으로 작아 근사가 부정확하다). 무승부는
    호출 전에 제외한다.
    """
    if n == 0:
        return 1.0
    k = max(wins, n - wins)
    tail = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--observe", choices=["demand", "sales"], default="demand")
    ap.add_argument("--out", default="results_levels.json")
    args = ap.parse_args()

    import forecasts
    from data import load_sample

    # 비용 변수는 한 글자로 두지 않는다 — 루프 안에서 부호검정 p값을 p에 담았다가
    # stockout=p로 넘어가 두 번째 레벨부터 품절이 공짜가 된 적이 있다(아래 p_value 참고).
    holding, stockout = HOLDING_COST, STOCKOUT_COST
    cover = LEAD_TIME + REVIEW_PERIOD
    sl = critical_ratio_multiperiod(holding, stockout, cover)
    print(f"[levels] h={holding} p={stockout} → 목표 SL {sl:.0%} | "
          f"L={LEAD_TIME} R={REVIEW_PERIOD} | {SIM_DAYS}일")

    bottom, _ = load_sample(args.n_series)
    agg = load_or_build()
    datasets = [(f"bottom({len(bottom)})", str(args.n_series), bottom)]
    for name in LEVEL_NAMES:
        keys, targets = agg[name]
        datasets.append((f"{name}({len(targets)})", f"{name}{len(targets)}", targets))

    results = {}
    for label, tag, targets in datasets:
        fc = forecasts.load_or_build(targets, tag)
        summary, per_policy = evaluate(targets, fc, holding=holding,
                                       stockout=stockout, observe=args.observe,
                                       raw=True)
        base = summary["fixed_qty"]["total_cost"]
        ranked = sorted(((k, v) for k, v in summary.items() if k != "oracle"),
                        key=lambda kv: kv[1]["total_cost"])

        # 평균 우위가 시리즈 단위 우위인지 페어드로 확인한다. 표본이 10~70개인
        # 집계 레벨에서는 평균 몇 %p 차이가 시리즈별로는 갈릴 수 있다.
        first, second = ranked[0][0], ranked[1][0]
        a = np.array([r["total_cost"] for r in per_policy[first]])
        b = np.array([r["total_cost"] for r in per_policy[second]])
        decided = a != b                      # 무승부는 부호 검정에서 제외
        wins = int((a < b)[decided].sum())
        n_decided = int(decided.sum())
        p_value = sign_test(wins, n_decided)

        results[label] = {
            "n_series": len(targets),
            "zero_share": round(zero_share(targets), 4),
            "winner_excl_oracle": first,
            "paired_vs_runner_up": {"runner_up": second, "wins": wins,
                                    "n_decided": n_decided, "n": len(targets),
                                    "n_ties": len(targets) - n_decided,
                                    "sign_test_p": round(p_value, 4)},
            "summary": summary,
        }
        print(f"\n[{label}] 0 비율 {zero_share(targets):.1%} | 대조군 대비 상대 비용")
        for name, s in ranked:
            print(f"    {name:<16}{s['total_cost'] / base - 1:>+8.1%}"
                  f"   fill(가중) {s['fill_rate_weighted']:.3f}"
                  f"   평균재고 {s['avg_on_hand']:>10.1f}")
        print(f"    → 승자: {first} | 2위 {second} 대비 시리즈 단위 "
              f"{wins}/{n_decided}승 (부호검정 p={p_value:.3f}"
              f"{', 무승부 ' + str(len(targets) - n_decided) + '건' if n_decided < len(targets) else ''})")

    print(f"\n{'레벨':<16}{'0비율':>8}{'승자':>18}{'2위 대비':>12}{'p':>8}")
    for label, r in results.items():
        pr = r["paired_vs_runner_up"]
        mark = "" if pr["sign_test_p"] < 0.05 else "  (유의하지 않음)"
        print(f"{label:<16}{r['zero_share']:>8.1%}{r['winner_excl_oracle']:>18}"
              f"{pr['wins']:>7}/{pr['n_decided']:<5}{pr['sign_test_p']:>8.3f}{mark}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sim_days": SIM_DAYS, "lead_time": LEAD_TIME,
                "review_period": REVIEW_PERIOD, "cover": cover,
                "holding_cost": holding, "stockout_cost": stockout,
                "target_service_level": sl,
                "observe": args.observe,
                "note": "레벨 간 절대 비용은 수요 규모가 달라 비교 불가 — 대조군 대비 상대값만 읽을 것"},
        "levels": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[levels] 저장: {out}")


if __name__ == "__main__":
    main()
