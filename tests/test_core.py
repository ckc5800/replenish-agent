import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import policies as P  # noqa: E402
from levels import zero_share  # noqa: E402
from run_sim import evaluate, quantile_at  # noqa: E402
from sim import aggregate, simulate  # noqa: E402

BASE = dict(lead_time=2, review_period=3, holding_cost=1.0, stockout_cost=9.0)


def run(demand, order_fn, history=None, **kw):
    history = np.ones(28) if history is None else history
    return simulate(np.asarray(history, float), np.asarray(demand, float),
                    order_fn, **{**BASE, **kw})


def test_accounting_identity_holds():
    """기초재고 + 입고 = 판매 + 기말재고. 시뮬레이터가 재고를 만들거나 잃지 않는다."""
    rng = np.random.default_rng(0)
    demand = rng.poisson(2.0, size=40).astype(float)
    r = run(demand, P.base_stock(P.ma_level(z=1.0)))
    assert r["initial_stock"] + r["received"] == pytest.approx(
        r["sales"] + r["final_on_hand"])
    assert r["sales"] + r["lost"] == pytest.approx(r["demand"])


def test_lead_time_offset_is_exact():
    """t=0에 낸 발주는 정확히 L일 뒤에 쓸 수 있어야 한다."""
    # 첫 리뷰에만 10개 발주하고 이후로는 발주하지 않는 정책
    def once(ctx):
        return 10.0 if ctx.review_idx == 0 else 0.0

    # 초기 재고 0, 수요는 매일 1 — L=2이므로 t=0,1은 품절, t=2부터 판매 가능
    r = run(np.ones(5), once, initial_stock=0.0)
    assert r["sales"] == pytest.approx(3.0)   # t=2,3,4
    assert r["lost"] == pytest.approx(2.0)    # t=0,1
    assert r["stockout_days"] == 2


def test_stockout_is_lost_not_backordered():
    """결품은 이월되지 않는다 — 나중에 재고가 들어와도 못 판 수요는 사라진다."""
    r = run([5.0, 0.0, 0.0], lambda ctx: 0.0, initial_stock=1.0)
    assert r["sales"] == pytest.approx(1.0)
    assert r["lost"] == pytest.approx(4.0)
    assert r["fill_rate"] == pytest.approx(0.2)


def test_zero_demand_series_has_nan_fill_rate():
    """수요 0을 fill rate 100%로 눙치면 서비스 수준이 부풀려진다."""
    r = run(np.zeros(6), lambda ctx: 0.0, initial_stock=0.0)
    assert np.isnan(r["fill_rate"])
    agg = aggregate([r, {**r, "demand": 10.0, "sales": 5.0, "fill_rate": 0.5}])
    assert agg["n_series_zero_demand"] == 1
    assert agg["fill_rate_macro"] == pytest.approx(0.5)      # NaN 제외
    assert agg["fill_rate_weighted"] == pytest.approx(0.5)


def test_base_stock_never_orders_negative():
    """재고 포지션이 목표를 넘어도 음수 발주(반품)로 가지 않는다."""
    order = P.base_stock(lambda ctx: 1.0)
    r = run(np.zeros(9), order, initial_stock=100.0)
    assert r["ordered_units"] == 0.0
    assert r["n_orders"] == 0


def test_fixed_qty_ignores_inventory_position():
    """자명한 대조군은 재고가 넘쳐도 계속 발주한다 — 그래서 대조군이다.

    수요를 1로 고정해 관측 창(전부 1)이 변하지 않게 두면 매 리뷰 1×3=3개씩,
    리뷰 t=0,3,6 세 번으로 정확히 9개가 나온다. 같은 조건에서 base-stock 정책은
    재고 100이 목표를 이미 넘으므로 한 번도 발주하지 않는다.
    """
    demand, order = np.ones(9), P.fixed_qty(review_period=3)
    r = run(demand, order, initial_stock=100.0)
    assert r["n_orders"] == 3
    assert r["ordered_units"] == pytest.approx(9.0)

    base = run(demand, P.base_stock(P.ma_level(z=1.0)), initial_stock=100.0)
    assert base["ordered_units"] == 0.0


def test_observe_sales_censors_history():
    """품절이 나면 판매 관측 정책은 수요를 과소추정해 더 적게 발주한다."""
    demand = np.full(12, 10.0)
    order = P.base_stock(P.ma_level(z=0.0))
    seen_demand = run(demand, order, initial_stock=0.0, observe="demand")
    seen_sales = run(demand, order, initial_stock=0.0, observe="sales")
    assert seen_sales["ordered_units"] < seen_demand["ordered_units"]
    assert seen_sales["fill_rate"] < seen_demand["fill_rate"]


def test_oracle_levels_handles_tail_window():
    """마지막 리뷰의 보호 구간은 시뮬레이션 구간을 넘어간다 — 크래시 대신 남은 만큼만."""
    demand = np.arange(10, dtype=float)
    levels = P.oracle_levels(demand, review_period=5, cover=7)
    assert len(levels) == 2
    assert levels[0] == pytest.approx(demand[0:7].sum())
    assert levels[1] == pytest.approx(demand[5:10].sum())   # 잘린 구간


def test_quantile_at_grid_and_interpolation():
    q = np.array([[1.0, 2.0, 4.0]])          # 격자 0.1 / 0.5 / 0.9
    levels = np.array([0.1, 0.5, 0.9])
    assert quantile_at(q, levels, 0.5)[0] == pytest.approx(2.0)     # 격자 위
    assert quantile_at(q, levels, 0.7)[0] == pytest.approx(3.0)     # 중간 보간
    assert quantile_at(q, levels, 0.01)[0] == pytest.approx(1.0)    # 격자 아래 클램프
    assert quantile_at(q, levels, 0.99)[0] == pytest.approx(4.0)    # 격자 위 클램프


def test_z_for_matches_normal_table():
    assert P.z_for(0.9) == pytest.approx(1.2816, abs=1e-4)
    assert P.z_for(0.5) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        P.z_for(1.0)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        run(np.ones(3), lambda ctx: 0.0, observe="guess")
    with pytest.raises(ValueError):
        run(np.ones(3), lambda ctx: 0.0, review_period=0)
    with pytest.raises(ValueError):
        run(np.ones(3), lambda ctx: -5.0)        # 음수 발주는 정책 버그
    with pytest.raises(ValueError):
        run(np.ones(3), lambda ctx: float("nan"))


def test_extract_numbers_survives_korean_units():
    """한국어 단위가 숫자에 바로 붙어도 소수부가 잘리면 안 된다.

    회귀 테스트 — (?![\\w]) 후행 조건을 쓰면 '개'가 \\w로 잡혀 백트래킹으로
    27.39가 27로 잘렸고, 근거 있는 숫자를 미근거로 집계했다.
    """
    from agent import extract_numbers, verify_numbers

    assert extract_numbers("목표 재고는 27.39개입니다") == [27.39]
    assert extract_numbers("1,234.5kg 주문") == [1234.5]
    assert extract_numbers("1. 첫째 항목 3개") == [3.0]      # 목록 번호는 제외
    # 콤마 없는 4자리 이상도 반드시 잡혀야 한다 — 놓치면 검사 대상에서 빠져
    # 근거율이 부풀려진다(집계 레벨은 수요가 네 자리라 전부 이 경로다)
    assert extract_numbers("재고 1234개") == [1234.0]
    assert extract_numbers("합계 43387.3") == [43387.3]
    v = verify_numbers("재고 0개, 목표 27.39개", {"on_hand": 0.0, "target": 27.39})
    assert v["n_unmatched"] == 0 and v["grounded_rate"] == 1.0


def test_verify_numbers_flags_invented_values():
    """도구 출력에 없는 숫자는 값까지 남겨 사람이 확인할 수 있어야 한다."""
    from agent import verify_numbers

    v = verify_numbers("목표 27.39개, 리드타임 30일", {"target": 27.39})
    assert v["n_unmatched"] == 1 and v["unmatched"] == [30.0]
    assert v["grounded_rate"] == pytest.approx(0.5)


def test_default_tolerance_absorbs_rounding_but_not_errors():
    """기본 허용 오차는 gate_eval의 변이 주입으로 고른 값(rel 0.001 / abs 0.005)이다.

    두 성질을 동시에 만족해야 한다 — 세 자리 사실을 두 자리로 인용한 정상 서술은
    통과하고, 그보다 큰 어긋남은 걸린다. 느슨해지면 검출률이 95.2%→80.1%로 떨어진다.
    """
    from agent import verify_numbers

    assert verify_numbers("평균 0.57개", {"recent_mean": 0.571})["n_unmatched"] == 0
    assert verify_numbers("평균 0.6개", {"recent_mean": 0.571})["n_unmatched"] == 1
    assert verify_numbers("목표 27.39개", {"target": 27.39})["n_unmatched"] == 0
    assert verify_numbers("목표 27.49개", {"target": 27.39})["n_unmatched"] == 1


def test_gate_cannot_tell_which_fact_a_claim_refers_to():
    """게이트의 구조적 한계 — 값이 '어떤' 사실과 맞기만 하면 통과한다.

    재고를 목표 재고 값으로 잘못 말해도 숫자 자체는 사실 목록에 있으므로 잡히지 않는다.
    허용 오차를 조여도 고쳐지지 않는 종류의 실패라 문서에 남긴다.
    """
    from agent import verify_numbers

    facts = {"on_hand": 3.0, "target_stock": 75.6}
    assert verify_numbers("현재 재고는 75.6개입니다", facts)["n_unmatched"] == 0


def test_ratio_facts_may_be_written_as_percent():
    """비율 사실의 백분율 표기는 정상 서술 — 오탐으로 잡으면 게이트를 못 믿는다."""
    from agent import verify_numbers

    v = verify_numbers("부족 비율이 100%입니다", {"shortage_ratio": 1.0})
    assert v["n_unmatched"] == 0
    v = verify_numbers("부족 비율이 42%입니다", {"shortage_ratio": 1.0})
    assert v["n_unmatched"] == 1


def test_parse_order_qty_reads_conclusion_line():
    from agent import parse_order_qty

    assert parse_order_qty("설명...\n발주수량: 1,052.5") == pytest.approx(1052.5)
    assert parse_order_qty("결론 없음") is None
    # 마크다운 강조가 라벨을 감싸도 읽어야 한다 — 못 읽으면 파서 결함이
    # 'LLM 파싱 실패'로 집계된다
    assert parse_order_qty("**발주수량**: 52") == pytest.approx(52.0)
    assert parse_order_qty("발주 수량은 약 52개") == pytest.approx(52.0)
    # 중간 계산에도 같은 라벨이 나온다 — 결론은 마지막 것이다
    assert parse_order_qty("발주수량: 10\n다시 계산\n발주수량: 52") == pytest.approx(52.0)


def test_evaluate_is_order_independent():
    """앞선 평가가 뒤 평가에 영향을 주면 안 된다.

    회귀 테스트 — 레벨을 순회하며 평가할 때 부호검정 p값을 품절 비용 변수 p에
    덮어써서, 두 번째 레벨부터 품절이 사실상 공짜가 됐다(승자가 통째로 뒤집혔다).
    같은 입력이면 호출 순서와 무관하게 같은 결과가 나와야 한다.
    """
    rng = np.random.default_rng(3)
    a_set = [rng.poisson(2.0, size=200).astype(float) for _ in range(3)]
    b_set = [rng.poisson(9.0, size=200).astype(float) for _ in range(3)]

    alone = evaluate(a_set, None, holding=1.0, stockout=126.0)
    evaluate(b_set, None, holding=1.0, stockout=126.0)
    after = evaluate(a_set, None, holding=1.0, stockout=126.0)
    for name in alone:
        assert alone[name]["total_cost"] == pytest.approx(after[name]["total_cost"])


def test_sign_test_matches_known_values():
    """부호 검정 — '애매하다'를 인상이 아니라 값으로 말하기 위한 도구."""
    from run_levels import sign_test

    assert sign_test(5, 10) == pytest.approx(1.0)             # 완전 무작위
    assert sign_test(9, 10) == pytest.approx(0.021484, abs=1e-6)
    assert sign_test(10, 10) == pytest.approx(0.001953, abs=1e-6)
    assert sign_test(40, 70) > 0.05        # store_dept의 40/70은 유의하지 않다
    assert sign_test(348, 500) < 0.001     # bottom의 348/500은 뚜렷하다
    assert sign_test(0, 0) == 1.0
    # 방향이 반대여도 같은 값 — 양측 검정이다
    assert sign_test(9, 10) == pytest.approx(sign_test(1, 10))


def test_zero_share_measures_intermittency():
    """간헐성 척도 — 바닥 레벨은 높고 집계할수록 0에 수렴한다."""
    assert zero_share([np.array([0.0, 1.0, 0.0, 2.0])]) == pytest.approx(0.5)
    assert zero_share([np.ones(10), np.zeros(10)]) == pytest.approx(0.5)


def test_evaluate_raw_returns_per_series_results():
    """페어드 비교에 쓰는 원자료 경로 — 정책마다 시리즈 수만큼 결과가 나와야 한다."""
    rng = np.random.default_rng(2)
    targets = [rng.poisson(2.0, size=200).astype(float) for _ in range(3)]
    summary, per_policy = evaluate(targets, None, holding=1.0, stockout=126.0,
                                   raw=True)
    assert set(summary) == set(per_policy)
    assert all(len(rs) == 3 for rs in per_policy.values())
    # 집계는 원자료의 합과 일치해야 한다
    for name, rs in per_policy.items():
        assert summary[name]["total_cost"] == pytest.approx(
            sum(r["total_cost"] for r in rs))


def test_higher_service_level_costs_more_inventory():
    """안전재고를 올리면 재고는 두꺼워지고 품절은 줄어든다 — 방향성 회귀 테스트."""
    rng = np.random.default_rng(1)
    demand = rng.poisson(3.0, size=60).astype(float)
    low = run(demand, P.base_stock(P.ma_level(z=0.0)))
    high = run(demand, P.base_stock(P.ma_level(z=P.z_for(0.95))))
    assert high["avg_on_hand"] > low["avg_on_hand"]
    assert high["lost"] <= low["lost"]
