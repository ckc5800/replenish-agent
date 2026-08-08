"""M5 로드와 계통 샘플링 — demand-forecast와 동일 규칙(결정적 stride).

두 프로젝트가 같은 시리즈 집합을 보므로 예측 지표(RMSSE/MASE)와 결정 지표
(비용/서비스 수준)를 같은 표본 위에서 직접 대조할 수 있다.
"""
import numpy as np
import pandas as pd

from config import DATA_DIR, DATASET_CONFIG, DATASET_ID

META_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def load_sample(n_series: int = 500, offset: int = 0):
    """(targets: list[np.ndarray], meta: DataFrame) 반환.

    offset>0이면 계통 추출 시작점을 밀어 겹치지 않는 대체 표본을 만든다(재현성 검증용).
    """
    tag = f"{n_series}" if offset == 0 else f"{n_series}_off{offset}"
    cache = DATA_DIR / f"m5_sample_{tag}.npz"
    meta_cache = DATA_DIR / f"m5_sample_{tag}_meta.parquet"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        targets = [np.asarray(t, dtype=float) for t in z["targets"]]
        return targets, pd.read_parquet(meta_cache)

    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="train")
    stride = max(1, len(ds) // n_series)
    idx = list(range(offset, len(ds), stride))[:n_series]
    rows = ds.select(idx)

    targets = [np.asarray(r["target"], dtype=float) for r in rows]
    start_dates = [str(r["timestamp"][0]) for r in rows]
    meta = pd.DataFrame([{c: r[c] for c in META_COLS} for r in rows])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache,
                        targets=np.array(targets, dtype=object),
                        start_dates=np.array(start_dates))
    meta.to_parquet(meta_cache, index=False)
    return targets, meta
