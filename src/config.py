"""프로젝트 공통 설정.

수요 예측은 demand-forecast(github.com/ckc5800/demand-forecast)와 같은 M5 데이터·
같은 계통 샘플 규칙을 쓴다. 이 프로젝트가 묻는 것은 예측 정확도가 아니라
그 예측으로 내린 '발주 결정'의 품질이다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"

DATASET_ID = "autogluon/chronos_datasets"
DATASET_CONFIG = "m5"      # 월마트 일별 판매 30,490 시리즈 (바닥 레벨, 간헐적 수요)

# --- 공급 파라미터 ---
LEAD_TIME = 7              # 발주 후 입고까지 (일)
REVIEW_PERIOD = 7          # 발주 주기 — 주 1회 리뷰
SIM_DAYS = 84              # 시뮬레이션 구간 = 28×3, demand-forecast 평가 구간과 동일

# --- 비용 파라미터 ---
# h는 '하루당' 보유비, p는 결품 1단위의 일회성 비용이다. 이 비대칭이 중요하다:
# 한 단위를 보호 구간 내내 들고 있으면 보유비가 h가 아니라 최대 h×cover만큼 나간다.
# 따라서 p가 h×cover보다 충분히 크지 않으면 재고를 쌓는 것 자체가 손해다.
# 기본값은 cover=14에서 다기간 임계비가 90%가 되도록 잡았다 (sweep_service.py로 실측 검증).
HOLDING_COST = 1.0         # 재고 1단위를 하루 보유하는 비용
STOCKOUT_COST = 126.0      # 결품 1단위의 비용 = 9 × h × cover


def critical_ratio(h: float = HOLDING_COST, p: float = STOCKOUT_COST) -> float:
    """교과서적인 단일 기간 뉴스벤더 임계비 p/(p+h).

    이 프로젝트 설정에서는 목표 서비스 수준을 과대 산정한다 — 보유비가 매일 붙는 것을
    한 번만 무는 것처럼 계산하기 때문. 비교용 기준선으로만 쓴다.
    """
    return p / (p + h)


def critical_ratio_multiperiod(h: float = HOLDING_COST, p: float = STOCKOUT_COST,
                               cover: int = LEAD_TIME + REVIEW_PERIOD) -> float:
    """보호 구간 길이를 보유비에 반영한 임계비 p / (p + h×cover).

    한 단위를 더 쌓았을 때 치르는 보유비를 '팔릴 때까지의 일수 × h'로 보고,
    그 상한을 보호 구간으로 잡은 근사다. 실측 최저 비용 지점과 얼마나 맞는지는
    sweep_service.py가 격자 탐색으로 확인한다.
    """
    return p / (p + h * cover)
