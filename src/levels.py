"""계층 집계 레벨의 발주 결정 — 간헐성이 사라지면 판정이 뒤집히는가.

demand-forecast의 예측 지표 실험에서 판정이 갈린 지점이 정확히 여기다: 바닥 레벨
(0 비율 55%)에서는 ma28이 이겼는데, store/store_dept/total로 합산해 0이 사라지자
Chronos가 전 레벨을 압승했다. 그렇다면 **결정 품질에서도 같은 역전이 일어나는가.**

집계 규칙은 demand-forecast와 동일하다 — 전체 30,490 시리즈를 공통 달력에 우측 정렬
(마지막 날짜가 단일한지 검증)한 뒤 합산한다. 두 프로젝트의 결론을 같은 축 위에서
비교하려면 집계 방식이 같아야 한다.

사용: python src/levels.py [--levels store,store_dept,total]
"""
import argparse

import numpy as np

from config import DATA_DIR, DATASET_CONFIG, DATASET_ID

CACHE = DATA_DIR / "levels.npz"
LEVEL_NAMES = ["store", "store_dept", "total"]


def build_levels() -> dict:
    """{level: (keys, targets)} — 우측 정렬 후 그룹 합산."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, split="train")
    n = len(ds)
    print(f"[levels] 전체 {n}개 시리즈 로드, 우측 정렬 검증 중")

    lengths, starts, stores, depts, targets = [], [], [], [], []
    for r in ds:
        targets.append(np.asarray(r["target"], dtype=np.float32))
        lengths.append(len(r["target"]))
        starts.append(np.datetime64(str(r["timestamp"][0])[:10]))
        stores.append(r["store_id"])
        depts.append(r["dept_id"])

    ends = np.array(starts) + np.array(lengths).astype("timedelta64[D]")
    if len(set(ends.tolist())) != 1:
        raise SystemExit(f"마지막 날짜가 단일하지 않음: {len(set(ends.tolist()))}종 "
                         f"— 우측 정렬 가정 실패, 합산하면 안 됨")
    print(f"[levels] 우측 정렬 확인 (공통 마지막 날짜 {ends[0]})")

    L = max(lengths)
    mat = np.zeros((n, L), dtype=np.float32)
    for i, y in enumerate(targets):
        mat[i, L - len(y):] = y   # 출시 이전 구간은 0 — 합산에 영향 없음

    def group_sum(keys):
        uniq = sorted(set(keys))
        pos = {k: j for j, k in enumerate(uniq)}
        arr = np.zeros((len(uniq), L), dtype=np.float32)
        for i, k in enumerate(keys):
            arr[pos[k]] += mat[i]
        return [str(k) for k in uniq], [arr[j].astype(float) for j in range(len(uniq))]

    out = {}
    out["store"] = group_sum(stores)
    out["store_dept"] = group_sum(list(zip(stores, depts)))
    out["total"] = (["ALL"], [mat.sum(axis=0).astype(float)])
    return out


def load_or_build() -> dict:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {name: (list(z[f"{name}_keys"]),
                       [np.asarray(t, dtype=float) for t in z[f"{name}_targets"]])
                for name in LEVEL_NAMES}
    levels = build_levels()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name, (keys, targets) in levels.items():
        payload[f"{name}_keys"] = np.array(keys)
        payload[f"{name}_targets"] = np.array(targets, dtype=object)
    np.savez_compressed(CACHE, **payload)
    print(f"[levels] 저장: {CACHE}")
    return levels


def zero_share(targets: list[np.ndarray]) -> float:
    """0인 날의 비율 — 간헐성의 척도. 바닥 레벨은 높고 집계할수록 0에 수렴한다."""
    return float(np.mean([np.mean(y == 0) for y in targets]))


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    levels = load_or_build()
    for name in LEVEL_NAMES:
        keys, targets = levels[name]
        print(f"  {name:12s} {len(targets):>4}개 시리즈 | 0 비율 {zero_share(targets):.1%} "
              f"| 일평균 수요 {np.mean([y[-84:].mean() for y in targets]):>10.1f}")


if __name__ == "__main__":
    main()
