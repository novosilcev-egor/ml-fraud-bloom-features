"""Слой 2: сборка матрицы признаков конкретного эксперимента из кандидатов слоя 1
(применение d_features.resolution, вычет forbidden_as_features и ключей extra_features.keys,
признаки фильтров extra_features.features).

Базовая матрица строится один раз; признаки фильтров строятся отдельно для каждого сплита
(правило 7) и присоединяются к его строкам через attach_filter_features."""

import pandas as pd

from src.families import expand_feature_list, get_forbidden_columns
from src.keys import key_columns


def _dedup_minus_forbidden(columns: list[str], forbidden: set[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for col in columns:
        if col in forbidden or col in seen:
            continue
        seen.add(col)
        result.append(col)
    return result


def filter_feature_columns(config: dict) -> list[str]:
    """Признаки на фильтрах (04 §8.2): имена словаря extra_features.features, все числовые (0/1/NaN)."""
    extra = config.get("extra_features") or {}
    return list(extra.get("features") or {})


def _base_feature_columns(config: dict) -> tuple[list[str], list[str]]:
    features = config["features"]

    numeric = expand_feature_list(features["numeric"], config)
    categorical = expand_feature_list(features["categorical"], config)

    for col, resolution in config["d_features"]["resolution"].items():
        if resolution == "raw":
            numeric.append(col)
        elif resolution == "norm":
            numeric.append(col + "Norm")
        elif resolution != "excluded":
            raise ValueError(f"{col}: неизвестная резолюция {resolution!r}")
    return numeric, categorical


def _forbidden(config: dict) -> set[str]:
    # ключи — служебные колонки; эксперимент не может дописать их в forbidden_as_features
    return set(get_forbidden_columns(config)) | set(key_columns(config))


def model_feature_columns(config: dict) -> tuple[list[str], list[str]]:
    """Полный состав признаков модели: базовые + признаки фильтров в конце numeric."""
    numeric, categorical = _base_feature_columns(config)
    numeric.extend(filter_feature_columns(config))
    forbidden = _forbidden(config)
    return _dedup_minus_forbidden(numeric, forbidden), _dedup_minus_forbidden(categorical, forbidden)


def _cast_int_like_float(s: pd.Series) -> pd.Series:
    """card2, card3, card5, addr1, addr2, id_13, ... — float64 с NaN, хотя по смыслу
    целочисленные коды. Прямой astype(str) даёт '1234.0'; здесь непустые значения
    сперва приводятся к nullable Int64, если колонка целочисленна по смыслу."""
    if s.dtype.kind != "f":
        return s
    non_null = s.dropna()
    if non_null.empty or not (non_null % 1 == 0).all():
        return s
    return s.astype("Int64")


def normalize_categorical_column(s: pd.Series, fill_value: str) -> pd.Series:
    """int (где применимо) -> fillna(fill_value) -> str, с гарантированным dtype
    object без NaN на выходе (астype(str) в pandas 3 с infer_string даёт расширение
    "str", а не object — поэтому явный map(str) + astype(object))."""
    s = _cast_int_like_float(s)
    filled = s.astype(object).where(s.notna(), fill_value)
    return filled.map(str).astype(object)


def build_matrix(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str]]:
    """Базовая матрица (без признаков фильтров — они зависят от сплита)."""
    numeric, categorical = model_feature_columns(config)
    filter_features = set(filter_feature_columns(config))
    numeric = [col for col in numeric if col not in filter_features]
    fill_value = config["features"]["categorical_fill"]

    X = df[numeric + categorical].copy()
    for col in categorical:
        X[col] = normalize_categorical_column(X[col], fill_value)

    return X, categorical


def attach_filter_features(X: pd.DataFrame, features: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Присоединяет признаки фильтров сплита к строкам X (индексы должны совпадать поэлементно)."""
    expected = filter_feature_columns(config)
    if list(features.columns) != expected:
        raise ValueError(f"признаки фильтров {list(features.columns)} не совпадают с extra_features.features {expected}")
    if not X.index.equals(features.index):
        raise ValueError("индексы строк матрицы и признаков фильтров не совпадают")
    overlap = set(expected) & set(X.columns)
    if overlap:
        raise ValueError(f"признаки фильтров уже есть в базовой матрице: {sorted(overlap)}")
    return pd.concat([X, features.astype("float64")], axis=1)
