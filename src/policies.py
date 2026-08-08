"""발주 정책 — 같은 시뮬레이터 위에서 비교되는 의사결정 규칙들.

전부 base-stock(목표 재고 S) 형태로 통일했다: q = max(0, S − 재고 포지션).
정책 간 차이는 오직 **S를 무엇으로 정하느냐**뿐이라, 결과 차이를 예측 품질 차이로
귀속시킬 수 있다. 유일한 예외가 fixed_qty로, 재고 포지션조차 보지 않는 자명한 대조군이다.

대조군을 두는 이유: 간헐 수요에서는 정교한 예측 없이도 그럴듯한 서비스 수준이 나온다.
대조군 대비 마진을 같이 보고하지 않으면 "잘 됐다"는 결론이 혼자 서 버린다.
"""
from statistics import NormalDist

import numpy as np

from sim import Context, OrderFn

MA_WINDOW = 28


def base_stock(level_fn) -> OrderFn:
    """목표 재고 S를 정하는 함수를 발주 정책으로 감싼다."""
    def order(ctx: Context) -> float:
        return max(0.0, float(level_fn(ctx)) - ctx.inventory_position)
    return order


def fixed_qty(review_period: int, window: int = MA_WINDOW) -> OrderFn:
    """자명한 대조군 — 매 리뷰마다 '최근 평균 수요 × 리뷰 주기'를 그대로 발주.

    예측도 없고 재고 포지션도 보지 않는다. 다른 정책은 최소한 이것보다는 나아야 한다.
    """
    def order(ctx: Context) -> float:
        return float(ctx.observed[-window:].mean()) * review_period
    return order


def ma_level(z: float, window: int = MA_WINDOW):
    """이동평균 + 정규 근사 안전재고.

    S = μ·cover + z·σ·√cover — 교과서적인 (R,S) 정책. 간헐 수요는 정규분포가 아니라
    이 근사가 최적이 아니지만, '예측 없이 통계만으로' 어디까지 가는지의 기준선이다.
    z=0이면 안전재고 없는 순수 평균 정책이 되어 안전재고의 기여를 분리해 볼 수 있다.
    """
    def level(ctx: Context) -> float:
        recent = ctx.observed[-window:]
        mu = float(recent.mean())
        sd = float(recent.std(ddof=0))
        return mu * ctx.cover + z * sd * np.sqrt(ctx.cover)
    return level


def table_level(levels: np.ndarray):
    """리뷰 시점별로 미리 계산해 둔 목표 재고를 그대로 쓴다.

    Chronos 분위수 예측과 oracle이 이 경로를 쓴다. 리뷰 시점이 결정적이라
    (t = 0, R, 2R, …) 사전 계산이 가능하다 — 단 observe='sales'로 이력이 시뮬레이션
    결과에 의존하게 되면 사전 계산이 성립하지 않는다.
    """
    def level(ctx: Context) -> float:
        return float(levels[ctx.review_idx])
    return level


def oracle_levels(demand: np.ndarray, review_period: int, cover: int) -> np.ndarray:
    """완벽 예측 상한 — 보호 구간의 실제 수요 합을 목표 재고로 삼는다.

    달성 가능한 최선이 아니라 '예측 오차가 0일 때의 비용'을 재는 자다. 정책 간
    격차가 이 상한까지의 거리에 비해 얼마나 큰지를 봐야 개선 여지를 알 수 있다.
    """
    n_reviews = int(np.ceil(len(demand) / review_period))
    out = np.zeros(n_reviews)
    for k in range(n_reviews):
        t = k * review_period
        out[k] = float(demand[t : t + cover].sum())
    return out


def z_for(service_level: float) -> float:
    """목표 서비스 수준(= 뉴스벤더 임계비)에 대응하는 정규 분위수."""
    if not 0 < service_level < 1:
        raise ValueError(f"서비스 수준은 (0,1) 구간 — 받은 값: {service_level}")
    return NormalDist().inv_cdf(service_level)
