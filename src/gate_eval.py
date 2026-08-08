"""검증 게이트 자체를 검증한다 — 이 게이트는 틀린 숫자를 실제로 잡는가.

여태 게이트가 보고한 것은 "걸린 개수"뿐이었다. 그건 게이트의 성능이 아니다.
놓치는 비율을 모르면 "근거율 97.9%"가 좋은 건지 게이트가 허술한 건지 알 수 없다.

방법(변이 주입): 실제 LLM 리포트에서 **이미 근거가 확인된 숫자**를 골라 값을 흔든 뒤
게이트에 다시 넣는다. 흔든 값은 정의상 도구 출력에 없으므로 게이트가 잡아야 한다.
잡지 못하면 그건 놓친 것이다.

  검출률 = 흔든 값이 미근거로 걸린 비율
  통과 원인 = 흔든 값이 우연히 **다른** 사실값의 허용 오차 안에 들어간 경우

허용 사실이 14개나 되고 오차가 ±0.5%라, 작게 흔들면 옆 사실값에 얹혀 통과할 수 있다.
그 취약점의 크기를 섭동 폭별로 재는 것이 이 스크립트의 목적이다.

사용: python src/gate_eval.py [--reports eval/results_agent.json]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import agent
from config import (EVAL_DIR, HOLDING_COST, LEAD_TIME, REVIEW_PERIOD, ROOT,
                    STOCKOUT_COST, critical_ratio_multiperiod)


def repo_relative(path: str) -> str:
    """결과 파일에 절대 경로를 남기지 않는다 — 공개 저장소에 사용자명이 새어 나간다."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name

# 곱셈 섭동은 상대 오차, 덧셈 섭동은 절대 오차를 흉내 낸다.
# 작은 폭을 일부러 포함한다 — 게이트가 어디서부터 눈이 머는지가 알고 싶은 것이다.
MULTIPLIERS = [1.005, 1.02, 1.1, 1.5, 2.0]
DELTAS = [0.1, 1.0, 10.0]
# 허용 오차는 반올림 표기를 흡수하려고 둔 것인데, 그만큼 틀린 숫자도 흡수한다.
# 어느 값을 쓸지는 감이 아니라 검출률 ↔ 오탐의 맞교환을 보고 정한다.
TOL_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01]
# 이 데이터의 사실값은 대부분 0~100이라 상대 허용보다 **절대 허용**이 구속조건이다.
# rel_tol만 흔들면 표가 평평해서 "허용 오차는 문제가 아니다"로 잘못 읽게 된다.
ABS_TOL_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]


def which_fact(value: float, facts: dict, rel_tol: float, abs_tol: float):
    """이 값을 흡수한 사실의 이름 — 놓친 이유를 사람이 확인할 수 있게."""
    for name, v in facts.items():
        v = float(v)
        if abs(value - v) <= max(abs_tol, rel_tol * abs(v)):
            return name
        if name.endswith("_ratio") and abs(value - v * 100) <= max(abs_tol,
                                                                  rel_tol * abs(v * 100)):
            return f"{name}×100"
    return None


def perturbations(text: str):
    """(설명, 원값, 새값, 변형된 텍스트) 목록 — 숫자 하나씩만 흔든다."""
    out = []
    for m in agent.NUM_RE.finditer(text):
        try:
            val = float(m.group().replace(",", ""))
        except ValueError:
            continue
        for f in MULTIPLIERS:
            new = round(val * f, 2)
            if new == val:
                continue          # 0은 곱해도 그대로라 섭동이 아니다
            out.append((f"×{f}", val, new,
                        text[:m.start()] + f"{new:g}" + text[m.end():]))
        for d in DELTAS:
            new = round(val + d, 2)
            out.append((f"+{d}", val, new,
                        text[:m.start()] + f"{new:g}" + text[m.end():]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=str(EVAL_DIR / "results_agent.json"))
    ap.add_argument("--n-series", type=int, default=500)
    ap.add_argument("--out", default="results_gate_eval.json")
    args = ap.parse_args()

    import forecasts
    from data import load_sample

    src = json.loads(open(args.reports, encoding="utf-8").read())
    reports = {r["sku"]: r["report"] for r in src["last_run_results"]["A"]}
    if not reports:
        raise SystemExit("arm A 리포트가 없다 — run_agent.py를 먼저 돌릴 것")

    targets, meta = load_sample(args.n_series)
    fc = forecasts.load_or_build(targets, str(args.n_series))
    sl = critical_ratio_multiperiod(HOLDING_COST, STOCKOUT_COST,
                                    LEAD_TIME + REVIEW_PERIOD)
    snaps = agent.collect_snapshots(targets, meta, fc, sl, HOLDING_COST, STOCKOUT_COST)
    facts_by_sku = {s["sku"]: agent.tool_facts(s)
                    for s in agent.select_exceptions(snaps, len(reports) * 4)}

    print(f"[gate] 리포트 {len(reports)}건에 변이 주입 | 배수 {MULTIPLIERS} 가감 {DELTAS}")

    by_kind: dict[str, dict] = {}
    missed_examples = []
    n_skipped = 0
    for sku, text in reports.items():
        facts = facts_by_sku.get(sku)
        if facts is None:
            n_skipped += 1
            continue
        base = agent.verify_numbers(text, facts)
        for kind, old, new, mutated in perturbations(text):
            # 원래부터 미근거였던 숫자를 흔든 경우는 검출력 측정에서 제외한다
            if any(abs(old - u) < 1e-9 for u in base["unmatched"]):
                continue
            v = agent.verify_numbers(mutated, facts)
            caught = any(abs(new - u) < 1e-6 for u in v["unmatched"])
            s = by_kind.setdefault(kind, {"n": 0, "caught": 0})
            s["n"] += 1
            s["caught"] += int(caught)
            if not caught and len(missed_examples) < 12:
                missed_examples.append({"sku": sku, "kind": kind,
                                        "original": old, "mutated": new,
                                        "absorbed_by": which_fact(new, facts,
                                                                  0.005, 0.05)})

    print(f"\n{'섭동':>8}{'주입':>7}{'검출':>7}{'검출률':>9}")
    total_n = total_c = 0
    for kind in [f"×{f}" for f in MULTIPLIERS] + [f"+{d}" for d in DELTAS]:
        s = by_kind.get(kind)
        if not s:
            continue
        total_n += s["n"]
        total_c += s["caught"]
        print(f"{kind:>8}{s['n']:>7}{s['caught']:>7}{s['caught'] / s['n']:>9.1%}")
    print(f"{'전체':>8}{total_n:>7}{total_c:>7}{total_c / total_n:>9.1%}")

    if missed_examples:
        print("\n  놓친 사례 (흔든 값이 어느 사실에 얹혔는가):")
        for e in missed_examples[:6]:
            print(f"    {e['sku']:<22} {e['kind']:>7}  {e['original']} → {e['mutated']}"
                  f"   ← {e['absorbed_by']}")
    if n_skipped:
        print(f"\n  * 사실 목록을 못 찾아 건너뛴 리포트 {n_skipped}건")

    # --- 놓친 이유를 둘로 가른다 ---
    # (a) 허용 오차가 넓어 **원래 그 사실**의 오차 안에 남은 경우 → 오차를 조이면 잡힌다
    # (b) 흔든 값이 **다른 사실**에 얹힌 경우 → 오차를 조여도 소용없다. 게이트가
    #     "이 숫자가 사실 목록에 있는가"만 보고 "이 주장에 맞는 사실인가"는 안 보기 때문
    same_fact = other_fact = 0
    for e in missed_examples:
        src_fact = which_fact(e["original"], facts_by_sku[e["sku"]], 0.005, 0.05)
        if e["absorbed_by"] == src_fact:
            same_fact += 1
        else:
            other_fact += 1

    def sweep(rel_tol: float, abs_tol: float) -> tuple[float, int, int]:
        caught = injected = flagged = total_nums = 0
        for sku, text in reports.items():
            facts = facts_by_sku.get(sku)
            if facts is None:
                continue
            base_v = agent.verify_numbers(text, facts, rel_tol=rel_tol, abs_tol=abs_tol)
            flagged += base_v["n_unmatched"]
            total_nums += base_v["n_numbers"]
            for kind, old, new, mutated in perturbations(text):
                if any(abs(old - u) < 1e-9 for u in base_v["unmatched"]):
                    continue
                injected += 1
                v = agent.verify_numbers(mutated, facts, rel_tol=rel_tol,
                                         abs_tol=abs_tol)
                caught += int(any(abs(new - u) < 1e-6 for u in v["unmatched"]))
        return (caught / injected if injected else 0.0), flagged, total_nums

    tol_rows = []
    print(f"\n  상대 허용 스윕 (절대 허용 0.05 고정)")
    print(f"{'rel_tol':>9}{'검출률':>9}{'정상인용 오탐':>16}")
    for tol in TOL_GRID:
        det, flagged, total_nums = sweep(tol, 0.05)
        tol_rows.append({"rel_tol": tol, "abs_tol": 0.05, "detection_rate": round(det, 4),
                         "flagged_on_clean": flagged, "total_numbers": total_nums})
        print(f"{tol:>9.2%}{det:>9.1%}{flagged:>10}/{total_nums:<5}")

    abs_rows = []
    print(f"\n  절대 허용 스윕 (상대 허용 0.5% 고정) — 이 데이터의 실제 구속조건")
    print(f"{'abs_tol':>9}{'검출률':>9}{'정상인용 오탐':>16}")
    for atol in ABS_TOL_GRID:
        det, flagged, total_nums = sweep(0.005, atol)
        abs_rows.append({"rel_tol": 0.005, "abs_tol": atol, "detection_rate": round(det, 4),
                         "flagged_on_clean": flagged, "total_numbers": total_nums})
        print(f"{atol:>9.3f}{det:>9.1%}{flagged:>10}/{total_nums:<5}")

    print(f"\n  놓친 사례의 원인 분해: 같은 사실의 오차에 남음 {same_fact}건 / "
          f"**다른 사실**에 얹힘 {other_fact}건")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / args.out
    out.write_text(json.dumps({
        "run": {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_reports": repo_relative(args.reports),
                "n_reports": len(reports),
                "multipliers": MULTIPLIERS, "deltas": DELTAS,
                "rel_tol": 0.005, "abs_tol": 0.05,
                "note": "이미 근거가 확인된 숫자만 흔들어 검출력을 잰다"},
        "by_kind": {k: {**v, "detection_rate": round(v["caught"] / v["n"], 4)}
                    for k, v in by_kind.items()},
        "overall": {"n": total_n, "caught": total_c,
                    "detection_rate": round(total_c / total_n, 4) if total_n else None},
        "rel_tol_sweep": tol_rows,
        "abs_tol_sweep": abs_rows,
        "missed_cause": {"same_fact_tolerance": same_fact,
                         "absorbed_by_other_fact": other_fact,
                         "note": "다른 사실에 얹힌 건은 허용 오차를 조여도 잡히지 않는다"},
        "missed_examples": missed_examples,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[gate] 저장: {out}")


if __name__ == "__main__":
    main()
