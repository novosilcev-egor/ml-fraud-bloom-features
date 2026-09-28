"""Ключи сущностей и связок (04_entities_eda, §1): служебные колонки для фильтров.
В модель не подаются — слой 2 исключает их имена (src/matrix.py).

Ключ — значения компонентов через разделитель; числовые компоненты приводятся к int;
ключ не определен (маркер key_undefined), если пуст хотя бы один компонент.
Компонент — колонка df или ранее объявленный ключ (порядок extra_features.keys)."""

import pandas as pd


def key_columns(config: dict) -> list[str]:
    extra = config.get("extra_features") or {}
    return list(extra.get("keys") or {})


def _column_component(s: pd.Series, separator: str) -> tuple[pd.Series, pd.Series]:
    """Строковое представление компонента-колонки и маска «пусто»."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        raise ValueError(f"{s.name}: category-колонка не поддерживается — ключ строится от сырых значений")

    if s.dtype.kind in "iuf":
        empty = s.isna()
        try:
            as_int = s.astype("Int64")
        except (TypeError, ValueError) as e:
            raise ValueError(f"{s.name}: числовой компонент ключа содержит нецелые значения") from e
        return as_int.astype(str).where(~empty, ""), empty

    if s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
        empty = s.isna()
        values = s.where(~empty, "").astype(str)
        empty = empty | (values == "")
        if values.str.contains(separator, regex=False).any():
            raise ValueError(f"{s.name}: значение компонента содержит разделитель ключа {separator!r}")
        return values, empty

    raise ValueError(f"{s.name}: неподдерживаемый dtype компонента ключа {s.dtype}")


def build_keys(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    extra = config.get("extra_features") or {}
    specs = extra.get("keys") or {}
    if not specs:
        return pd.DataFrame(index=df.index)

    separator = extra["key_separator"]
    undefined = extra["key_undefined"]

    keys: dict[str, pd.Series] = {}
    for name, components in specs.items():
        parts, any_empty = [], pd.Series(False, index=df.index)
        for component in components:
            if component in keys:
                values = keys[component]
                empty = values == undefined
            elif component in specs:
                raise ValueError(f"ключ {name!r}: компонент {component!r} объявлен позже — порядок keys важен")
            elif component in df.columns:
                values, empty = _column_component(df[component], separator)
            else:
                raise ValueError(f"ключ {name!r}: компонент {component!r} не найден ни среди колонок, ни среди ключей")
            parts.append(values)
            any_empty |= empty

        key = parts[0].str.cat(parts[1:], sep=separator) if len(parts) > 1 else parts[0]
        keys[name] = key.where(~any_empty, undefined).rename(name)

    return pd.DataFrame(keys, index=df.index)
