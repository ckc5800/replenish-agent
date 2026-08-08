"""리뷰 시점별 Chronos 분위수 예측을 미리 계산해 캐시한다.

시뮬레이션 루프 안에서 모델을 부르지 않는 이유: 리뷰 시점이 결정적이고(t = 0, R, 2R, …)
observe='demand'에서는 각 시점의 컨텍스트가 시뮬레이션 결과와 무관하다. 따라서 전부
사전 계산할 수 있고, 정책 비교가 모델 추론 시간에 좌우되지 않는다.
(observe='sales'로 이력이 검열되면 이 전제가 깨진다 — 그 경로는 온라인 호출이 필요하다.)

사용: python src/forecasts.py [--n-series 500]
"""
import argparse
import time
from pathlib import Path

import numpy as np

from config import DATA_DIR, LEAD_TIME, REVIEW_PERIOD, SIM_DAYS

MODEL_ID = "autogluon/chronos-bolt-small"
CONTEXT_LEN = 512          # demand-forecast의 민감도 실험에서 256~2048이 ±0.5% 이내였다
BATCH = 64
# bolt가 학습한 분위수 격자. 격자 밖(0.95, 0.99 등)은 외삽이라 요청하지 않는다.
QLEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def cache_path(tag: str) -> Path:
    """tag는 시리즈 집합을 식별한다 — 바닥 레벨은 '500', 집계 레벨은 'store10' 등."""
    return DATA_DIR / f"chronos_review_q_{tag}_L{LEAD_TIME}R{REVIEW_PERIOD}D{SIM_DAYS}.npz"


def n_reviews() -> int:
    return int(np.ceil(SIM_DAYS / REVIEW_PERIOD))


def build(targets: list[np.ndarray]) -> dict:
    """(n_series, n_reviews, cover, n_q) 분위수와 (…, cover) 평균을 만든다."""
    import torch
    from chronos import BaseChronosPipeline

    cover = LEAD_TIME + REVIEW_PERIOD
    R = n_reviews()
    pipe = BaseChronosPipeline.from_pretrained(MODEL_ID, device_map="cpu",
                                               torch_dtype=torch.float32)

    # (시리즈, 리뷰) 쌍을 한 줄로 펴서 배치로 넘긴다
    contexts, slots = [], []
    for i, y in enumerate(targets):
        sim_start = len(y) - SIM_DAYS
        if sim_start <= 0:
            raise ValueError(f"시리즈 {i}의 길이 {len(y)}가 SIM_DAYS={SIM_DAYS}에 부족")
        for k in range(R):
            end = sim_start + k * REVIEW_PERIOD      # 이 시점까지 관측, 다음 cover일 예측
            contexts.append(torch.tensor(y[max(0, end - CONTEXT_LEN):end],
                                         dtype=torch.float32))
            slots.append((i, k))

    q_out = np.zeros((len(targets), R, cover, len(QLEVELS)))
    mean_out = np.zeros((len(targets), R, cover))
    t0 = time.perf_counter()
    for b in range(0, len(contexts), BATCH):
        chunk = contexts[b : b + BATCH]
        q, mean = pipe.predict_quantiles(chunk, prediction_length=cover,
                                         quantile_levels=QLEVELS)
        q = np.clip(q.numpy(), 0, None)         # (B, cover, n_q) — 음수 판매량은 없다
        mean = np.clip(mean.numpy(), 0, None)   # (B, cover)
        for j, (i, k) in enumerate(slots[b : b + BATCH]):
            q_out[i, k] = q[j]
            mean_out[i, k] = mean[j]
        done = min(b + BATCH, len(contexts))
        print(f"\r[forecast] {done}/{len(contexts)} 컨텍스트", end="", flush=True)
    print(f"  ({round(time.perf_counter() - t0, 1)}s)")

    return {"quantiles": q_out, "mean": mean_out,
            "qlevels": np.array(QLEVELS), "n_series": len(targets)}


def load_or_build(targets: list[np.ndarray], tag: str) -> dict:
    path = cache_path(tag)
    if path.exists():
        z = np.load(path)
        return {"quantiles": z["quantiles"], "mean": z["mean"],
                "qlevels": z["qlevels"], "n_series": int(z["n_series"])}
    out = build(targets)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print(f"[forecast] 저장: {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-series", type=int, default=500)
    args = ap.parse_args()

    from data import load_sample

    targets, _ = load_sample(args.n_series)
    print(f"[forecast] {len(targets)}개 시리즈 × {n_reviews()}회 리뷰, "
          f"cover={LEAD_TIME + REVIEW_PERIOD}일, q={QLEVELS}")
    load_or_build(targets, str(args.n_series))


if __name__ == "__main__":
    main()
