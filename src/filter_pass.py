"""Проход построения признаков на фильтрах (04_entities_eda, §3, §5, §6, §9.4; бэклог bloom, задача 5).

Поток — строки train, затем test, в порядке TransactionDT. Для каждого сплита — отдельный
проход (правило 7): F пополняется только фродовыми строками обучающей части сплита, S — всеми
строками. По умолчанию проход обрывается на последней строке валидационной части: признаки строки
зависят только от более ранних строк, а метрики фильтра отражают его состояние на момент валидации (§9.2).

Продление прохода (эксперимент filter_update, 06 §2, режим «заморожен»; бэклог update, задача U2):
с end_block проход идет до последней строки MonthBlock = end_block. Строки за валидационной частью
не входят ни в обучающую, ни в валидационную часть: F на них заморожен и содержит метки только
обучающей части, S пополняется как обычно — меняется только длина прохода, не правила наполнения.
Значение end_block — из configs/filter_update.yaml; пайплайн обучения его не задает.

Каждый фильтр проходит поток своим njit-циклом по правилу query-then-update: на строке i сначала
запрос (ответ «ключ был в фильтре до строки i»), затем вставка. Фильтры независимы, поэтому это
эквивалентно общему циклу по строкам. Признаки собираются из ответов векторно.

Вставка задается позицией выпуска release: строка вставляется перед запросом строки release.
Мгновенная вставка (S; F при label_delay.mode = none) — release = i + 1, что совпадает
с query-then-update. Блочная задержка меток (§9.4, правило 2; label_delay.mode = block): фродовая
строка обучающей части из блока MonthBlock = b выпускается перед первой строкой блока > b или
перед первой строкой валидационной части, если та раньше. На валидационной части F заморожен
и содержит все метки обучающей части.

В режиме bloom рядом с каждым фильтром ведется теневая точная структура на тех же запросах
и вставках: фактический FPR и точное число различных вставок (n_new фильтра — оценка снизу)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from src.capacity import LABELED_FAMILIES, UNLABELED_FAMILIES
from src.hashing import FilterHashes, filter_names
from src.structures import (
    BloomFilter,
    ExactSet,
    bloom_insert,
    bloom_query,
    exact_insert,
    exact_query,
    make_structure,
)

(_F,) = LABELED_FAMILIES     # черные списки
(_S,) = UNLABELED_FAMILIES   # «виденные»

FilterName = tuple[str, str]


@dataclass
class FilterPass:
    features: pd.DataFrame                     # полная длина потока; NaN на строках за концом прохода
    answers: dict[FilterName, np.ndarray]      # ответы структуры эксперимента, длина = конец прохода
    truth: dict[FilterName, np.ndarray]        # ответы теневой точной структуры (только bloom)
    metrics: pd.DataFrame                      # строка на фильтр


# ---------------------------------------------------------------------
# Поток
# ---------------------------------------------------------------------


def stream_hashes(train: FilterHashes, test: FilterHashes) -> FilterHashes:
    """train, затем test: обе части уже в порядке TransactionDT, test целиком позже train."""
    if train.filters.keys() != test.filters.keys():
        raise ValueError("хеши train и test построены для разных наборов фильтров")
    filters = {
        name: tuple(np.concatenate([a, b]) for a, b in zip(train.filters[name], test.filters[name]))
        for name in train.filters
    }
    return FilterHashes(np.concatenate([train.transaction_id, test.transaction_id]), filters)


# ---------------------------------------------------------------------
# njit-ядра: query-then-update, одинаковый обход у bloom и exact (правило 8)
# ---------------------------------------------------------------------


# insert_rows — вставляемые строки по возрастанию, release — их позиции выпуска (неубывают):
# очередь с одним указателем. Хвост очереди вставляется после цикла, чтобы метрики фильтра
# отражали все вставки прохода.


@njit(cache=True)
def _exact_pass(slots, stats, h1, h2, query_mask, insert_rows, release, answers):
    ptr = 0
    for i in range(h1.shape[0]):
        while ptr < insert_rows.shape[0] and release[ptr] <= i:
            j = insert_rows[ptr]
            exact_insert(slots, h1[j], h2[j], stats)
            ptr += 1
        if query_mask[i]:
            answers[i] = exact_query(slots, h1[i], h2[i], stats)
    while ptr < insert_rows.shape[0]:
        j = insert_rows[ptr]
        exact_insert(slots, h1[j], h2[j], stats)
        ptr += 1


@njit(cache=True)
def _bloom_pass(bits, m, k, bstats, slots, estats, h1, h2, query_mask, insert_rows, release, answers, truth):
    ptr = 0
    for i in range(h1.shape[0]):
        while ptr < insert_rows.shape[0] and release[ptr] <= i:
            j = insert_rows[ptr]
            bloom_insert(bits, m, k, h1[j], h2[j], bstats)
            exact_insert(slots, h1[j], h2[j], estats)
            ptr += 1
        if query_mask[i]:
            answers[i] = bloom_query(bits, m, k, h1[i], h2[i])
            truth[i] = exact_query(slots, h1[i], h2[i], estats)
    while ptr < insert_rows.shape[0]:
        j = insert_rows[ptr]
        bloom_insert(bits, m, k, h1[j], h2[j], bstats)
        exact_insert(slots, h1[j], h2[j], estats)
        ptr += 1


# ---------------------------------------------------------------------
# Задержка меток (04 §9.4, правило 2)
# ---------------------------------------------------------------------

LABEL_DELAY_MODES = ("none", "block")


def _label_delay_mode(config: dict) -> str:
    mode = config["extra_features"].get("label_delay", {}).get("mode")
    if mode not in LABEL_DELAY_MODES:
        raise ValueError(f"extra_features.label_delay.mode = {mode!r}: поддерживаются {list(LABEL_DELAY_MODES)}")
    return mode


def _release_positions(
    insert_mask: np.ndarray, month_block: np.ndarray, eval_start: int, delayed: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Вставляемые строки и позиции их выпуска. delayed — блочная задержка (только F при mode = block):
    выпуск перед первой строкой следующего блока, но не позже первой строки валидационной части."""
    rows = np.flatnonzero(insert_mask)
    if not delayed:
        return rows, rows + 1
    next_block = np.searchsorted(month_block, month_block[rows], side="right")
    return rows, np.minimum(next_block, eval_start)


# ---------------------------------------------------------------------
# Признаки: какие фильтры нужны семейству (04 §8.2)
# ---------------------------------------------------------------------


def _required_filters(spec: dict) -> list[FilterName]:
    family = spec["family"]
    if family == "blacklist":
        return [(_F, spec["key"])]
    if family == "context":
        return [(_S, spec["base"]), (_S, spec["pair"])]
    if family == "whitelist":
        return [(_S, spec["key"]), (_F, spec["key"])]
    raise ValueError(f"неизвестное семейство признака {family!r}: поддерживаются blacklist, context, whitelist")


def _check_features(config: dict) -> None:
    declared = set(filter_names(config))
    for name, spec in config["extra_features"]["features"].items():
        missing = [f"{f}:{k}" for f, k in _required_filters(spec) if (f, k) not in declared]
        if missing:
            raise ValueError(f"признак {name}: фильтры {missing} не объявлены в extra_features.filters")


def _feature(spec: dict, answers: dict, defined: dict) -> np.ndarray:
    if spec["family"] == "blacklist":
        f = (_F, spec["key"])
        return np.where(defined[f], answers[f], np.nan)
    if spec["family"] == "context":
        base, pair = (_S, spec["base"]), (_S, spec["pair"])
        known_base = defined[base] & defined[pair] & answers[base]
        return np.where(known_base, ~answers[pair], np.nan)
    s, f = (_S, spec["key"]), (_F, spec["key"])
    return np.where(defined[s], answers[s] & ~answers[f], np.nan)


# ---------------------------------------------------------------------
# Проход сплита
# ---------------------------------------------------------------------


def _check_split(
    hashes: FilterHashes,
    is_fraud: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    month_block: np.ndarray,
    end_block: int | None = None,
) -> tuple[int, int]:
    """Возвращает начало валидационной части и конец прохода: позиция первой строки eval и последней
    строки прохода + 1 (по умолчанию — последней строки eval, с end_block — последней строки этого блока)."""
    n = hashes.transaction_id.shape[0]
    arrays = (("is_fraud", is_fraud), ("train_mask", train_mask), ("eval_mask", eval_mask), ("month_block", month_block))
    for name, a in arrays:
        if a.shape != (n,):
            raise ValueError(f"{name}: {a.shape[0]} строк, поток: {n} строк")
    if (train_mask & eval_mask).any():
        raise ValueError("обучающая и валидационная части сплита пересекаются")
    eval_pos = np.flatnonzero(eval_mask)
    if eval_pos.size == 0:
        raise ValueError("валидационная часть сплита пуста")
    train_pos = np.flatnonzero(train_mask)
    if train_pos.size and train_pos[-1] > eval_pos[0]:
        raise ValueError("строки обучающей части идут позже валидационной — сплит не по времени")
    if np.isnan(is_fraud[train_mask]).any():
        raise ValueError("в обучающей части сплита есть строки без метки")
    end = int(eval_pos[-1]) + 1
    if end_block is not None:
        if end_block < month_block[end - 1]:
            raise ValueError(
                f"end_block = {end_block} раньше блока последней строки валидационной части ({month_block[end - 1]})"
            )
        if not (month_block == end_block).any():
            raise ValueError(f"end_block = {end_block}: в потоке нет строк этого блока")
        end = int(np.flatnonzero(month_block == end_block)[-1]) + 1
    if (np.diff(month_block[:end]) < 0).any():
        raise ValueError("month_block убывает по потоку — поток не в порядке TransactionDT")
    return int(eval_pos[0]), end


def _fpr_counts(answers: np.ndarray, truth: np.ndarray, queried: np.ndarray) -> dict:
    negatives = queried & ~truth
    n_neg = int(negatives.sum())
    n_fp = int((negatives & answers).sum())
    return {
        "n_queries": int(queried.sum()),
        "n_negatives": n_neg,
        "n_false_positives": n_fp,
        "fpr_actual": n_fp / n_neg if n_neg else np.nan,
    }


def run_filter_pass(
    hashes: FilterHashes,
    is_fraud: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    month_block: np.ndarray,
    capacities: dict[FilterName, int],
    config: dict,
    end_block: int | None = None,
) -> FilterPass:
    """Проход одного сплита по потоку hashes (stream_hashes).

    is_fraud — метки по потоку (на test — NaN); train_mask / eval_mask — обучающая и валидационная
    части сплита; month_block — MonthBlock по потоку (задержка меток, §9.4); capacities — из
    filter_capacities (размер фильтра одинаков во всех сплитах); end_block — конец прохода:
    None — последняя строка валидационной части, иначе — последняя строка этого MonthBlock
    (не раньше блока последней строки валидационной части; filter_update, 06 §2)."""
    extra = config["extra_features"]
    kind = extra["structure"]
    delay_labels = _label_delay_mode(config) == "block"
    is_fraud = np.asarray(is_fraud, dtype=np.float64)
    train_mask, eval_mask = np.asarray(train_mask, dtype=bool), np.asarray(eval_mask, dtype=bool)
    month_block = np.asarray(month_block, dtype=np.int64)
    eval_start, end = _check_split(hashes, is_fraud, train_mask, eval_mask, month_block, end_block)
    _check_features(config)

    add_f = train_mask[:end] & (is_fraud[:end] == 1)
    in_eval = eval_mask[:end]

    answers, truth, defined, rows = {}, {}, {}, []
    for family, key in filter_names(config):
        name = (family, key)
        h1, h2, def_ = (np.ascontiguousarray(a[:end]) for a in hashes.filters[name])
        insert_mask = def_ & add_f if family == _F else def_
        insert_rows, release = _release_positions(
            insert_mask, month_block[:end], eval_start, delayed=delay_labels and family == _F
        )
        fpr = extra["fpr_f"] if family == _F else extra["fpr_s"]
        structure = make_structure(kind, capacities[name], fpr, config)
        ans = np.zeros(end, dtype=bool)

        if isinstance(structure, BloomFilter):
            shadow = make_structure("exact", capacities[name], fpr, config)
            tru = np.zeros(end, dtype=bool)
            _bloom_pass(
                structure.bits, structure.m, structure.k, structure.stats,
                shadow.slots, shadow.stats, h1, h2, def_, insert_rows, release, ans, tru,
            )
            truth[name] = tru
            n_distinct = shadow.metrics()["n_new"]
        else:
            assert isinstance(structure, ExactSet)
            _exact_pass(structure.slots, structure.stats, h1, h2, def_, insert_rows, release, ans)
            tru = ans
            n_distinct = structure.metrics()["n_new"]

        answers[name], defined[name] = ans, def_
        overall = _fpr_counts(ans, tru, def_)
        on_eval = {f"{k}_eval": v for k, v in _fpr_counts(ans, tru, def_ & in_eval).items()}
        rows.append(
            {
                "filter": f"{family}:{key}",
                "family": family,
                "key": key,
                "fpr_target": fpr if kind == "bloom" else np.nan,
                **structure.metrics(),
                "n_distinct": n_distinct,
                **overall,
                **on_eval,
            }
        )

    n = hashes.transaction_id.shape[0]
    features = {}
    for fname, spec in extra["features"].items():
        values = np.full(n, np.nan)
        values[:end] = _feature(spec, answers, defined)
        features[fname] = values

    return FilterPass(
        features=pd.DataFrame(features),
        answers=answers,
        truth=truth,
        metrics=pd.DataFrame(rows),
    )
