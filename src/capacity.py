"""Емкости фильтров (04_entities_eda, §9.2; бэклог bloom, задача 4).

n — точное число различных элементов, вставляемых в проходе для сабмита:
* F (черные списки) — различные определенные ключи среди фродовых транзакций всего train;
* S («виденные») — различные определенные ключи в train и test (метки не используются).

Используется только размер множества, не его содержимое — утечки нет. Емкость не зависит
от ε, структуры и сплита: размер фильтра фиксирован во всех сплитах (в фолдах CV фильтр
недозаполнен, фактический FPR ниже целевого — это отражается в отчете, а не скрывается).

Считаются различные h1 — ровно то, что вставляет точная структура; отсутствие коллизий
h1 на реальных данных проверяется тестами (задачи 2 и 4)."""

import numpy as np
import pandas as pd

from src.hashing import FilterHashes, filter_names

_SUPPORTED_MODE = "exact_count_submit_pass"
LABELED_FAMILIES = {"F"}    # пополняются метками обучающей части (правило 7)
UNLABELED_FAMILIES = {"S"}  # пополняются на всех строках


def _check_capacity(config: dict) -> None:
    mode = config["extra_features"]["capacity"]["mode"]
    if mode != _SUPPORTED_MODE:
        raise ValueError(f"capacity.mode = {mode!r}: реализован только {_SUPPORTED_MODE!r}")
    unknown = set(config["extra_features"]["filters"]) - LABELED_FAMILIES - UNLABELED_FAMILIES
    if unknown:
        raise ValueError(
            f"filters: неизвестные семейства {sorted(unknown)}; "
            f"поддерживаются {sorted(LABELED_FAMILIES | UNLABELED_FAMILIES)}"
        )


def _check_labels(train: FilterHashes, is_fraud: np.ndarray) -> np.ndarray:
    is_fraud = np.asarray(is_fraud)
    if is_fraud.shape != train.transaction_id.shape:
        raise ValueError(f"метки: {is_fraud.shape[0]} строк, хеши train: {train.transaction_id.shape[0]} строк")
    return is_fraud == 1


def _distinct(*h1_parts: np.ndarray) -> int:
    return int(np.unique(np.concatenate(h1_parts)).size)


def capacity_table(train: FilterHashes, test: FilterHashes, is_fraud: np.ndarray, config: dict) -> pd.DataFrame:
    """Строка на фильтр в порядке filter_names: n и состав прохода для сабмита.
    rows_inserted — число вставок (строк с определенным ключом, для F — фродовых в train);
    n_train / n_test — различные ключи по частям (только S)."""
    _check_capacity(config)
    fraud = _check_labels(train, is_fraud)

    rows = []
    for family, key in filter_names(config):
        h1_train, _, defined_train = train.filters[(family, key)]
        h1_test, _, defined_test = test.filters[(family, key)]
        if family in LABELED_FAMILIES:
            mask = defined_train & fraud
            n = _distinct(h1_train[mask])
            row = {"source": "train isFraud=1", "rows_inserted": int(mask.sum()), "n_train": np.nan, "n_test": np.nan}
        else:
            ins_train, ins_test = h1_train[defined_train], h1_test[defined_test]
            n = _distinct(ins_train, ins_test)
            row = {
                "source": "train+test",
                "rows_inserted": int(ins_train.size + ins_test.size),
                "n_train": _distinct(ins_train),
                "n_test": _distinct(ins_test),
            }
        rows.append({"filter": f"{family}:{key}", "family": family, "key": key, "n": n, **row})

    columns = ["filter", "family", "key", "n", "source", "rows_inserted", "n_train", "n_test"]
    return pd.DataFrame(rows, columns=columns)


def filter_capacities(
    train: FilterHashes, test: FilterHashes, is_fraud: np.ndarray, config: dict
) -> dict[tuple[str, str], int]:
    """(семейство, ключ) → n для make_structure; хеши train/test — из load_or_build_hashes."""
    table = capacity_table(train, test, is_fraud, config)
    return {(r.family, r.key): int(r.n) for r in table.itertuples(index=False)}
