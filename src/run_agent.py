"""발주 에이전트 실행 + A/B 실측 — 계산을 도구에 맡길 때와 LLM에 맡길 때.

측정하는 것:
  arm A (tool_math) — 리포트에 등장한 숫자 중 도구 출력으로 뒷받침되는 비율(근거율)
  arm B (llm_math)  — LLM이 직접 계산한 발주량이 도구 정답과 얼마나 어긋나는지

같은 조건을 여러 번 돌린다. temperature=0이어도 반복 간 지표가 흔들리기 때문이다
(arm B 정답 일치가 같은 조건에서 4~6/20). 한 번 측정한 값을 결론으로 쓰면 안 된다.

주의 — 한 실행에서 3회 반복이 전부 같은 값으로 나온 적이 있는데, 그걸 보고
"편차 없음"으로 판단했다가 프로세스를 다시 띄우니 편차가 드러났다. 프로세스 내
반복만으로 결정성을 단정하면 안 된다.

(초기에 arm B 정답률이 8/20에서 5/20으로 바뀐 것은 편차가 아니라 예외 선별을
품절 위험 단독에서 품절·과재고 양방향으로 바꿔 **SKU 집합 자체가 달라진** 탓이었다.
원인이 다른 두 종류의 변동이 겹쳐 있었다.)

파이프라인 단계(선별·리포트·검증)는 전부 트레이스에 남는다. 지연 p95와 토큰을
단계별로 봐야 어디를 고칠지 알 수 있다.

사용: python src/run_agent.py [--top-n 20] [--repeats 3] [--model qwen2.5:3b]
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np

import agent
import trace as tracing
from config import (EVAL_DIR, HOLDING_COST, LEAD_TIME, REVIEW_PERIOD,
                    STOCKOUT_COST, critical_ratio_multiperiod)


def run_once(selected, arms, model, sl, tr, rep: int) -> dict:
    """한 번의 전체 통과. 반복 호출해 런 간 편차를 드러낸다."""
    results = {"A": [], "B": []}
    for n, snap in enumerate(selected, 1):
        facts = agent.tool_facts(snap)

        if "A" in arms:
            with tr.step("report_tool_math", sku=snap["sku"], repeat=rep) as box:
                r = agent.chat(agent.prompt_a(snap), model=model)
                box["prompt_tokens"] = r["prompt_tokens"]
                box["completion_tokens"] = r["completion_tokens"]
            with tr.step("verify_tool_math", sku=snap["sku"], repeat=rep) as box:
                v = agent.verify_numbers(r["text"], facts)
                box.update(v)
                # ok는 '단계가 정상 수행됐는가'로 두고 게이트 합격은 따로 남긴다.
                # 겹쳐 쓰면 트레이스의 실패율이 무엇을 세는지 모호해진다.
                box["gate_pass"] = v["n_unmatched"] == 0
            results["A"].append({"sku": snap["sku"], **v, "report": r["text"]})

        if "B" in arms:
            with tr.step("report_llm_math", sku=snap["sku"], repeat=rep) as box:
                r = agent.chat(agent.prompt_b(snap, sl), model=model)
                box["prompt_tokens"] = r["prompt_tokens"]
                box["completion_tokens"] = r["completion_tokens"]
            with tr.step("verify_llm_math", sku=snap["sku"], repeat=rep) as box:
                llm_q = agent.parse_order_qty(r["text"])
                truth = snap["order_qty"]
                err = None if llm_q is None else abs(llm_q - truth) / max(truth, 1.0)
                box.update({"llm_order_qty": llm_q, "tool_order_qty": truth,
                            "rel_error": None if err is None else round(err, 4),
                            "gate_pass": err is not None and err <= 0.005})
            results["B"].append({"sku": snap["sku"], "llm_order_qty": llm_q,
                                 "tool_order_qty": truth,
                                 "rel_error": None if err is None else round(err, 4),
                                 "report": r["text"]})
        print(f"\r  반복 {rep + 1} 진행 {n}/{len(selected)}", end="", flush=True)
    print()
    return results


def summarize(results: dict) -> dict:
    out = {}
    if results["A"]:
        rates = [r["grounded_rate"] for r in results["A"]
                 if r["grounded_rate"] is not None]
        out["A_tool_math"] = {
            "n": len(results["A"]),
            "n_reports_fully_grounded": sum(1 for r in results["A"]
                                            if r["n_unmatched"] == 0),
            "grounded_rate_mean": round(float(np.mean(rates)), 4) if rates else None,
            "total_numbers": sum(r["n_numbers"] for r in results["A"]),
            "total_unmatched": sum(r["n_unmatched"] for r in results["A"]),
        }
    if results["B"]:
        parsed = [r for r in results["B"] if r["rel_error"] is not None]
        errs = [r["rel_error"] for r in parsed]
        out["B_llm_math"] = {
            "n": len(results["B"]),
            "n_unparseable": len(results["B"]) - len(parsed),
            "n_exact": sum(1 for e in errs if e <= 0.005),
            "rel_error_median": round(float(np.median(errs)), 4) if errs else None,
            "rel_error_p90": round(float(np.percentile(errs, 90)), 4) if errs else None,
            # 크기 오차보다 방향 오류가 실무에서 더 비싸다 — 안 사도 될 걸 사거나,
            # 사야 할 걸 안 사거나. 상대오차 하나로 뭉뚱그리면 이게 안 보인다.
            "n_false_order": sum(1 for r in parsed if r["tool_order_qty"] == 0
                                 and r["llm_order_qty"] > 0),
            "n_missed_order": sum(1 for r in parsed if r["tool_order_qty"] > 0
                                  and r["llm_order_qty"] == 0),
        }
    return out


def spread(values: list[float]) -> dict | None:
    """반복 간 평균과 폭. 폭을 같이 안 보이면 1회 측정치를 결론으로 읽게 된다."""
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"mean": round(float(np.mean(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--top-n", type=int, default=20, help="예외 선별 후 리포트할 SKU 수")
    ap.add_argument("--model", default=agent.DEFAULT_MODEL)
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--repeats", type=int, default=3,
                    help="같은 조건 반복 횟수. 편차가 없다는 것도 측정으로 확인한다")
    ap.add_argument("--out", default="results_agent.json")
    args = ap.parse_args()

    import forecasts
    from data import load_sample

    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    targets, meta = load_sample(args.n_series)
    fc = forecasts.load_or_build(targets, str(args.n_series))
    sl = critical_ratio_multiperiod(HOLDING_COST, STOCKOUT_COST,
                                    LEAD_TIME + REVIEW_PERIOD)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tr = tracing.Trace(EVAL_DIR / f"trace_agent_{run_id}.jsonl", run_id,
                       meta={"model": args.model, "top_n": args.top_n,
                             "repeats": args.repeats, "n_series": len(targets),
                             "service_level": sl, "arms": arms})

    print(f"[agent] {len(targets)}개 SKU 스냅샷 수집 → 예외 상위 {args.top_n}개 | "
          f"모델 {args.model} | 반복 {args.repeats}회 | 목표 SL {sl:.0%}")

    with tr.step("collect_snapshots") as box:
        snaps = agent.collect_snapshots(targets, meta, fc, sl,
                                        HOLDING_COST, STOCKOUT_COST)
        box["n"] = len(snaps)

    with tr.step("select_exceptions") as box:
        selected = agent.select_exceptions(snaps, args.top_n)
        box["n_selected"] = len(selected)
        box["n_shortage"] = sum(1 for s in selected if s["shortage_ratio"] > 0)
        box["n_excess"] = sum(1 for s in selected if s["excess_ratio"] > 0)
    print(f"[agent] 예외 선별: 전체 {len(snaps)}개 중 {len(selected)}개 "
          f"(품절 위험 {box['n_shortage']}건 / 과재고 {box['n_excess']}건)")

    per_repeat, last_results = [], None
    try:
        for rep in range(args.repeats):
            last_results = run_once(selected, arms, args.model, sl, tr, rep)
            per_repeat.append(summarize(last_results))
    except agent.OllamaError as e:
        tr.event("aborted", error=str(e))
        print(f"\n  ! LLM 호출 실패로 중단: {e}")
        if not per_repeat:
            tr.close()
            raise SystemExit(1)

    across = {}
    if any("A_tool_math" in s for s in per_repeat):
        across["A_tool_math"] = {
            "repeats": len(per_repeat),
            "grounded_rate": spread([s["A_tool_math"]["grounded_rate_mean"]
                                     for s in per_repeat if "A_tool_math" in s]),
            "fully_grounded_reports": spread(
                [s["A_tool_math"]["n_reports_fully_grounded"]
                 for s in per_repeat if "A_tool_math" in s]),
        }
    if any("B_llm_math" in s for s in per_repeat):
        b = [s["B_llm_math"] for s in per_repeat if "B_llm_math" in s]
        across["B_llm_math"] = {
            "repeats": len(b),
            "n_exact": spread([x["n_exact"] for x in b]),
            "rel_error_median": spread([x["rel_error_median"] for x in b]),
            "n_false_order": spread([x["n_false_order"] for x in b]),
            "n_missed_order": spread([x["n_missed_order"] for x in b]),
            "n_unparseable": spread([x["n_unparseable"] for x in b]),
            "rel_error_note": "분모는 max(도구 발주량, 1.0) — 정답 0인 건의 오차 발산 방지",
        }

    print(f"\n[결과] {args.top_n}개 SKU × {len(per_repeat)}회 반복 (평균 [최소~최대])")
    if "A_tool_math" in across:
        a = across["A_tool_math"]
        g, f = a["grounded_rate"], a["fully_grounded_reports"]
        print(f"  arm A 도구 계산 + LLM 서술 — 근거율 {g['mean']:.1%} "
              f"[{g['min']:.1%}~{g['max']:.1%}] | 전부 근거 있는 리포트 "
              f"{f['mean']:.1f}/{args.top_n} [{f['min']:.0f}~{f['max']:.0f}]")
    if "B_llm_math" in across:
        b = across["B_llm_math"]
        e, m, fo = b["n_exact"], b["rel_error_median"], b["n_false_order"]
        print(f"  arm B LLM이 직접 계산 — 정답 일치 {e['mean']:.1f}/{args.top_n} "
              f"[{e['min']:.0f}~{e['max']:.0f}] | 상대오차 중앙값 {m['mean']:.1%} "
              f"[{m['min']:.1%}~{m['max']:.1%}]")
        print(f"      방향 오류: 불필요 발주 {fo['mean']:.1f}건 "
              f"[{fo['min']:.0f}~{fo['max']:.0f}], 발주 누락 "
              f"{b['n_missed_order']['mean']:.1f}건, 파싱 실패 "
              f"{b['n_unparseable']['mean']:.1f}건")

    tr.close()
    steps = tracing.summarize(tracing.load(tr.path))
    print("\n[트레이스] 단계별 지연·토큰")
    for name, s in steps.items():
        print(f"  {name:<22} n={s['n']:<4} p50 {s['latency_ms_p50']:>8.1f}ms "
              f"p95 {s['latency_ms_p95']:>8.1f}ms  실패 {s['fail_rate']:.0%} "
              f"토큰 {s['prompt_tokens']}+{s['completion_tokens']}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "run_id": run_id, "model": args.model, "top_n": args.top_n,
                "repeats": args.repeats, "n_series": len(targets),
                "service_level": sl, "arms": arms, "trace": tr.path.name},
        "across_repeats": across, "per_repeat": per_repeat,
        "steps": steps, "last_run_results": last_results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[agent] 저장: {out} / 트레이스 {tr.path.name}")


if __name__ == "__main__":
    main()
