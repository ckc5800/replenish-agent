"""주기적 리뷰 재고 시뮬레이터 — 예측을 '발주 결정'으로 바꾼 뒤 결과를 회계한다.

하루의 처리 순서는 지표를 바꾸므로 고정한다:

    1) 입고   — 오늘 도착 예정분이 on_hand에 더해진다
    2) 판매   — sales = min(on_hand, demand), 모자란 만큼은 lost sales (백오더 없음)
    3) 발주   — 리뷰일이면 정책이 수량 q를 정하고, L일 뒤 도착으로 파이프라인에 넣는다
    4) 회계   — 보유비 h × 기말 on_hand, 품절비 p × 결품 수량

설계 근거:
- **lost sales**: 소매 바닥 레벨은 결품 시 고객이 기다리지 않는다. 백오더 모델이면
  fill rate가 같아도 비용 구조가 달라지므로 결과를 섞어 읽으면 안 된다.
- **관측 검열(observe)**: 품절이 나면 실판매 < 실수요라 이력이 잘린다. 정책이 판매만
  보면 수요를 과소추정해 하향 나선에 빠진다(SCM의 고전적 함정). 기본은 observe=
  "demand"(수요를 관측할 수 있다고 가정)이고, "sales"로 두면 검열된 세계를 시뮬레이션한다.
  두 세계의 차이 자체가 실험 대상이다.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Context:
    """발주 시점에 정책이 볼 수 있는 것 전부. 미래는 들어있지 않다."""

    review_idx: int          # 몇 번째 리뷰인가 (0부터)
    t: int                   # 시뮬레이션 구간 내 일자 인덱스
    on_hand: float           # 창고에 있는 수량
    inventory_position: float  # on_hand + 아직 도착하지 않은 발주분
    observed: np.ndarray     # 오늘까지 관측한 이력 (사전 이력 + 시뮬레이션 구간)
    cover: int               # 보호 구간 = 리드타임 + 리뷰 주기 (일)


OrderFn = Callable[[Context], float]


def simulate(history: np.ndarray, demand: np.ndarray, order_fn: OrderFn, *,
             lead_time: int, review_period: int, holding_cost: float,
             stockout_cost: float, initial_stock: float | None = None,
             observe: str = "demand", on_review=None) -> dict:
    """한 시리즈를 시뮬레이션하고 결정 품질 지표를 돌려준다.

    history   — 시뮬레이션 시작 이전의 실제 수요(정책의 초기 이력)
    demand    — 시뮬레이션 구간의 실제 수요
    on_review — (ctx, q)를 받는 콜백. 발주 시점의 상태와 결정을 밖으로 흘려보낸다.
                에이전트가 '오늘 무엇을 발주할지' 판단할 때 보는 것과 같은 스냅샷이라,
                시뮬레이션과 에이전트가 서로 다른 세계를 보지 않도록 여기서 공급한다.
    """
    if observe not in ("demand", "sales"):
        raise ValueError(f"observe는 'demand' 또는 'sales' — 받은 값: {observe!r}")
    if lead_time < 0 or review_period < 1:
        raise ValueError("lead_time >= 0, review_period >= 1 이어야 한다")

    T = len(demand)
    cover = lead_time + review_period
    # 도착 예정 파이프라인. 마지막 발주가 구간을 넘어 도착할 수 있어 여유를 둔다.
    arrivals = np.zeros(T + lead_time + 1)

    if initial_stock is None:
        # 정책과 무관한 동일 출발점 — 최근 28일 평균 수요로 보호 구간을 덮는다.
        initial_stock = float(history[-28:].mean()) * cover
    on_hand = float(initial_stock)

    observed = list(history)
    daily_on_hand = np.zeros(T)
    orders: list[tuple[int, float]] = []
    sales_total = lost_total = holding = stockout = received_total = 0.0
    stockout_days = 0

    for t in range(T):
        received_total += float(arrivals[t])
        on_hand += arrivals[t]

        d = float(demand[t])
        sales = min(on_hand, d)
        lost = d - sales
        on_hand -= sales

        if t % review_period == 0:
            # arrivals[t]는 이미 on_hand에 반영됐으므로 미도착분은 t+1 이후만 센다
            ip = on_hand + float(arrivals[t + 1:].sum())
            ctx = Context(review_idx=t // review_period, t=t,
                          on_hand=on_hand, inventory_position=ip,
                          observed=np.asarray(observed, dtype=float),
                          cover=cover)
            q = float(order_fn(ctx))
            if q < 0 or not np.isfinite(q):
                raise ValueError(f"발주량은 유한한 0 이상이어야 한다 (t={t}, q={q})")
            if q > 0:
                arrivals[t + lead_time] += q
                orders.append((t, q))
            if on_review is not None:
                on_review(ctx, q)

        observed.append(d if observe == "demand" else sales)
        daily_on_hand[t] = on_hand
        sales_total += sales
        lost_total += lost
        holding += holding_cost * on_hand
        stockout += stockout_cost * lost
        stockout_days += int(lost > 0)

    demand_total = float(demand.sum())
    return {
        "demand": demand_total,
        "sales": sales_total,
        "lost": lost_total,
        # 수요가 0인 시리즈는 fill rate가 정의되지 않는다 — 0/0을 1.0으로 눙치지 않는다
        "fill_rate": (sales_total / demand_total) if demand_total > 0 else float("nan"),
        "stockout_days": stockout_days,
        "avg_on_hand": float(daily_on_hand.mean()),
        "holding_cost": holding,
        "stockout_cost": stockout,
        "total_cost": holding + stockout,
        "n_orders": len(orders),
        "ordered_units": float(sum(q for _, q in orders)),
        # 회계 항등식: initial_stock + received == sales + final_on_hand
        "initial_stock": float(initial_stock),
        "received": received_total,
        "final_on_hand": on_hand,
    }


def aggregate(results: list[dict]) -> dict:
    """시리즈별 결과를 합친다.

    fill rate는 두 가지로 보고한다 — 판매량 가중(총판매/총수요)과 시리즈 단순 평균.
    간헐 수요에서는 둘의 결론이 갈릴 수 있어(수요가 적은 시리즈가 평균을 지배) 한쪽만
    보고하면 판정이 뒤집힌다.
    """
    demand = sum(r["demand"] for r in results)
    sales = sum(r["sales"] for r in results)
    per_series = np.array([r["fill_rate"] for r in results], dtype=float)
    finite = per_series[~np.isnan(per_series)]
    return {
        "n_series": len(results),
        "fill_rate_weighted": (sales / demand) if demand > 0 else float("nan"),
        "fill_rate_macro": float(finite.mean()) if len(finite) else float("nan"),
        "n_series_zero_demand": int(np.isnan(per_series).sum()),
        "total_cost": sum(r["total_cost"] for r in results),
        "holding_cost": sum(r["holding_cost"] for r in results),
        "stockout_cost": sum(r["stockout_cost"] for r in results),
        "avg_on_hand": float(np.mean([r["avg_on_hand"] for r in results])),
        "stockout_day_rate": float(np.mean([r["stockout_days"] for r in results])),
        "ordered_units": sum(r["ordered_units"] for r in results),
    }
