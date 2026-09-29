"""Диагностика признаков фильтров: обучающая часть сплита против валидационной (бэклог bloom,
задачи 7a, 6a). Для каждого признака на каждой части — доля срабатываний, доля NaN, доля фрода
среди значений 1 и 0 и lift = fraud_rate_1 / fraud_rate_0; lift_ratio_train_to_eval — во сколько
раз признак на обучающей части «сильнее», чем на валидационной. На test меток нет — метрики
с метками там NaN."""

import numpy as np
import pandas as pd

PARTS = ("train", "eval")


def _fraud_rate(y: np.ndarray, rows: np.ndarray) -> float:
    labels = y[rows]
    labels = labels[~np.isnan(labels)]
    return float(labels.mean()) if labels.size else np.nan


def _part_stats(values: np.ndarray, y: np.ndarray) -> dict:
    ones, zeros = values == 1, values == 0
    fraud_rate_1, fraud_rate_0 = _fraud_rate(y, ones), _fraud_rate(y, zeros)
    return {
        "share_1": float(ones.mean()),
        "share_nan": float(np.isnan(values).mean()),
        "fraud_rate_1": fraud_rate_1,
        "fraud_rate_0": fraud_rate_0,
        "lift": fraud_rate_1 / fraud_rate_0 if fraud_rate_0 > 0 else np.nan,
    }


def train_vs_eval(features: pd.DataFrame, is_fraud: np.ndarray, train_mask: np.ndarray, eval_mask: np.ndarray) -> pd.DataFrame:
    """Строка на признак; features, is_fraud и маски — по одним и тем же строкам."""
    is_fraud = np.asarray(is_fraud, dtype=np.float64)
    masks = {"train": np.asarray(train_mask, dtype=bool), "eval": np.asarray(eval_mask, dtype=bool)}
    rows = []
    for name in features.columns:
        values = features[name].to_numpy(dtype=np.float64)
        row = {"feature": name}
        for part in PARTS:
            stats = _part_stats(values[masks[part]], is_fraud[masks[part]])
            row.update({f"{k}_{part}": v for k, v in stats.items()})
        row["lift_ratio_train_to_eval"] = row["lift_train"] / row["lift_eval"]
        rows.append(row)
    return pd.DataFrame(rows)
