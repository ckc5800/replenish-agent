"""비용 구조 스윕 — 정책 순위가 h:p 비율에 얼마나 의존하는지 잰다.

한 조합(h=1, p=9)의 결과만 보고하면 "어느 정책이 낫다"는 결론이 사실은 내가 고른
비용 파라미터의 그림자일 수 있다. 품절이 비싸질수록 두껍게 쌓는 정책이 유리해지므로,
역전이 어디서 일어나는지를 같이 보고해야 결론이 선다.

주의 — 공정성 한계: chronos-bolt의 분위수 격자는 0.9가 상한이라 목표 서비스 수준이
0.9를 넘으면 chronos_comono는 q90에서 클램프된다(실제 목표보다 얇게 쌓는다).
해당 행은 clamped로 표시하며, 그 구간의 comono 열세는 정책이 아니라 격자 한계 탓이다.

사용: python src/sweep_cost.py [--n-series 500]
"""
import argparse
import json
from datetime import datetime, timezone

from config import (EVAL_DIR, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS,
                    critical_ratio_multiperiod)
from run_sim import evaluate

# h=1 고정, p만 움직인다. p가 h×cover(=14)보다 작으면 보호 구간 내내 무는 보유비가
# 품절비를 넘어 '아무것도 쌓지 않는 것'이 최적이 된다 — 그 퇴화 구간(p=9)도 남겨 둔다.
STOCKOUT_COSTS = [9.0, 28.0, 70.0, 126.0, 280.0, 1260.0]
HOLDING = 1.0
CHRONOS_QMAX = 0.9      # bolt 격자 상한


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--observe", choices=["demand", "sales"], default="demand")
    ap.add_argument("--out", default="results_cost_sweep.json")
    args = ap.parse_args()

    import forecasts
    from data import load_sample

    targets, _ = load_sample(args.n_series)
    fc = forecasts.load_or_build(targets, str(args.n_series))

    print(f"[sweep] {len(targets)}개 시리즈 | L={LEAD_TIME} R={REVIEW_PERIOD} | "
          f"{SIM_DAYS}일 | h={HOLDING} 고정, p 스윕 {STOCKOUT_COSTS}")

    rows = []
    for p in STOCKOUT_COSTS:
        sl = critical_ratio_multiperiod(HOLDING, p, LEAD_TIME + REVIEW_PERIOD)
        summary = evaluate(targets, fc, holding=HOLDING, stockout=p,
                           observe=args.observe)
        winner = min(summary.items(), key=lambda kv: kv[1]["total_cost"])[0]
        rows.append({"stockout_cost": p, "service_level": sl,
                     "chronos_clamped": sl > CHRONOS_QMAX,
                     "winner_excl_oracle": min(
                         ((k, v) for k, v in summary.items() if k != "oracle"),
                         key=lambda kv: kv[1]["total_cost"])[0],
                     "winner": winner, "summary": summary})

    names = [n for n in rows[0]["summary"] if n != "oracle"]
    print(f"\n{'p/h':>5}{'목표SL':>8}  " + "".join(f"{n:>17}" for n in names)
          + f"{'최저(오라클제외)':>18}")
    for r in rows:
        cells = ""
        best = r["winner_excl_oracle"]
        for n in names:
            s = r["summary"][n]
            cells += f"{s['total_cost']:>12,.0f}{'*' if n == best else ' '}    "
        flag = " ←clamped" if r["chronos_clamped"] else ""
        print(f"{r['stockout_cost']:>5.0f}{r['service_level']:>8.0%}  {cells}"
              f"{best:>16}{flag}")

    print("\n  * 표시가 해당 비용 구조에서 최저 비용 정책 (oracle은 상한이라 제외)")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_series": len(targets), "sim_days": SIM_DAYS,
                "lead_time": LEAD_TIME, "review_period": REVIEW_PERIOD,
                "holding_cost": HOLDING, "stockout_costs": STOCKOUT_COSTS,
                "observe": args.observe, "chronos_quantile_max": CHRONOS_QMAX},
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sweep] 저장: {out}")


if __name__ == "__main__":
    main()
