"""Фильтр Блума и точная структура на numba (04_entities_eda, §9.1; бэклог bloom, задача 3).

Два уровня:
* ядра @njit над numpy-массивами — скалярные вставка / запрос; их вызывает njit-цикл
  прохода построения признаков (задача 5);
* обертки BloomFilter / ExactSet с общим интерфейсом: батч-операции и метрики.

Обе структуры принимают готовые хеши ключа (h1, h2) из src/hashing.py. Фильтр строит
k позиций по double hashing g_i = (h1 + i*h2) mod m; точная структура — хеш-таблица
с открытой адресацией, элемент — h1, h2 игнорируется (единая сигнатура, правило 8).

Арифметика в ядрах — строго uint64: в numba uint64 в паре с int64 дает float64."""

import math

import numpy as np
from numba import njit

_WORD_BITS = np.dtype(np.uint64).itemsize * 8
_BITS_PER_BYTE = 8

# stats фильтра: [вызовов insert, «новых» — вставок, изменивших хотя бы один бит]
# stats точной структуры: [вызовов insert, различных элементов, флаг «вставлен h1 = 0»]
_INSERTS, _NEW, _HAS_ZERO = 0, 1, 2
_BLOOM_STATS_LEN, _EXACT_STATS_LEN = 2, 3

STRUCTURE_KINDS = ("bloom", "exact")


# ---------------------------------------------------------------------
# Фильтр Блума
# ---------------------------------------------------------------------


def bloom_params(n: int, fpr: float) -> tuple[int, int]:
    """Оптимальные m и k (04 §9.1): m = -n ln ε / (ln 2)², k = round(m/n · ln 2).
    k считается от неокругленного m; затем m округляется вверх до кратного 64."""
    if n < 1:
        raise ValueError(f"емкость n должна быть ≥ 1, получено {n}")
    if not 0.0 < fpr < 1.0:
        raise ValueError(f"целевой FPR должен лежать в (0, 1), получено {fpr}")
    m_raw = -n * math.log(fpr) / math.log(2) ** 2
    k = max(1, round(m_raw / n * math.log(2)))
    m = math.ceil(m_raw / _WORD_BITS) * _WORD_BITS
    return m, k


@njit(cache=True)
def bloom_insert(bits, m, k, h1, h2, stats):
    """Ставит k бит ключа. True, если изменился хотя бы один бит («новый» для фильтра)."""
    m = np.uint64(m)
    word_bits = np.uint64(_WORD_BITS)
    one = np.uint64(1)
    g = np.uint64(h1) % m
    step = np.uint64(h2) % m
    changed = False
    for _ in range(k):
        word = g // word_bits
        mask = one << (g % word_bits)
        if (bits[word] & mask) == 0:
            bits[word] |= mask
            changed = True
        g += step
        if g >= m:
            g -= m
    stats[_INSERTS] += 1
    if changed:
        stats[_NEW] += 1
    return changed


@njit(cache=True)
def bloom_query(bits, m, k, h1, h2):
    m = np.uint64(m)
    word_bits = np.uint64(_WORD_BITS)
    one = np.uint64(1)
    g = np.uint64(h1) % m
    step = np.uint64(h2) % m
    for _ in range(k):
        if (bits[g // word_bits] & (one << (g % word_bits))) == 0:
            return False
        g += step
        if g >= m:
            g -= m
    return True


@njit(cache=True)
def _bloom_insert_many(bits, m, k, h1, h2, stats):
    for i in range(h1.shape[0]):
        bloom_insert(bits, m, k, h1[i], h2[i], stats)


@njit(cache=True)
def _bloom_query_many(bits, m, k, h1, h2):
    out = np.empty(h1.shape[0], dtype=np.bool_)
    for i in range(h1.shape[0]):
        out[i] = bloom_query(bits, m, k, h1[i], h2[i])
    return out


# ---------------------------------------------------------------------
# Точная структура: множество h1, открытая адресация, линейное пробирование.
# 0 — маркер пустого слота; элемент h1 = 0 хранится флагом stats[_HAS_ZERO].
# ---------------------------------------------------------------------


def exact_slots(n: int, load_factor: float) -> int:
    if n < 1:
        raise ValueError(f"емкость n должна быть ≥ 1, получено {n}")
    if not 0.0 < load_factor < 1.0:
        raise ValueError(f"load_factor должен лежать в (0, 1), получено {load_factor}")
    return math.ceil(n / load_factor)


@njit(cache=True)
def exact_insert(slots, h1, h2, stats):
    """True, если элемента не было. h2 не используется."""
    stats[_INSERTS] += 1
    h1 = np.uint64(h1)
    zero = np.uint64(0)
    if h1 == zero:
        if stats[_HAS_ZERO] == 1:
            return False
        stats[_HAS_ZERO] = 1
        stats[_NEW] += 1
        return True

    size = np.uint64(slots.shape[0])
    one = np.uint64(1)
    i = h1 % size
    while True:
        v = slots[i]
        if v == h1:
            return False
        if v == zero:
            # хотя бы один слот остается пустым — иначе запрос отсутствующего не завершится
            if stats[_NEW] - stats[_HAS_ZERO] + 1 >= slots.shape[0]:
                raise ValueError("хеш-таблица точной структуры заполнена: вставок больше емкости")
            slots[i] = h1
            stats[_NEW] += 1
            return True
        i += one
        if i == size:
            i = zero


@njit(cache=True)
def exact_query(slots, h1, h2, stats):
    """stats нужен только для флага h1 = 0; h2 не используется."""
    h1 = np.uint64(h1)
    zero = np.uint64(0)
    if h1 == zero:
        return stats[_HAS_ZERO] == 1

    size = np.uint64(slots.shape[0])
    one = np.uint64(1)
    i = h1 % size
    while True:
        v = slots[i]
        if v == h1:
            return True
        if v == zero:
            return False
        i += one
        if i == size:
            i = zero


@njit(cache=True)
def _exact_insert_many(slots, h1, h2, stats):
    for i in range(h1.shape[0]):
        exact_insert(slots, h1[i], h2[i], stats)


@njit(cache=True)
def _exact_query_many(slots, h1, h2, stats):
    out = np.empty(h1.shape[0], dtype=np.bool_)
    for i in range(h1.shape[0]):
        out[i] = exact_query(slots, h1[i], h2[i], stats)
    return out


# ---------------------------------------------------------------------
# Обертки с общим интерфейсом
# ---------------------------------------------------------------------


def _as_u64(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.uint64)


class BloomFilter:
    """Фильтр Блума емкости n с целевым FPR ε (достигается после n различных вставок).

    Метрика n_new — вставки, изменившие хотя бы один бит: оценка СНИЗУ числа различных
    вставленных ключей (ключ, все биты которого уже стояли, не считается). Точное число
    различных в отчет берется из параллельной точной структуры (задача 5)."""

    kind = "bloom"

    def __init__(self, n: int, fpr: float):
        self.n_capacity = n
        self.fpr_target = fpr
        self.m, self.k = bloom_params(n, fpr)
        self.bits = np.zeros(self.m // _WORD_BITS, dtype=np.uint64)
        self.stats = np.zeros(_BLOOM_STATS_LEN, dtype=np.int64)

    def insert_many(self, h1: np.ndarray, h2: np.ndarray) -> None:
        _bloom_insert_many(self.bits, self.m, self.k, _as_u64(h1), _as_u64(h2), self.stats)

    def query_many(self, h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
        return _bloom_query_many(self.bits, self.m, self.k, _as_u64(h1), _as_u64(h2))

    def metrics(self) -> dict:
        fill = int(np.bitwise_count(self.bits).sum()) / self.m
        return {
            "structure": self.kind,
            "n_capacity": self.n_capacity,
            "m": self.m,
            "k": self.k,
            "n_inserts": int(self.stats[_INSERTS]),
            "n_new": int(self.stats[_NEW]),
            "bytes": self.m // _BITS_PER_BYTE,
            "bytes_min": math.nan,
            "fill": fill,
            "fpr_theoretical": fill**self.k,
            "slots": math.nan,
            "load": math.nan,
        }


class ExactSet:
    """Множество 64-битных хешей h1: хеш-таблица с открытой адресацией на uint64,
    ceil(n / load_factor) слотов. n_new — точное число различных вставленных элементов."""

    kind = "exact"

    def __init__(self, n: int, load_factor: float):
        self.n_capacity = n
        self.slots = np.zeros(exact_slots(n, load_factor), dtype=np.uint64)
        self.stats = np.zeros(_EXACT_STATS_LEN, dtype=np.int64)

    def insert_many(self, h1: np.ndarray, h2: np.ndarray) -> None:
        _exact_insert_many(self.slots, _as_u64(h1), _as_u64(h2), self.stats)

    def query_many(self, h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
        return _exact_query_many(self.slots, _as_u64(h1), _as_u64(h2), self.stats)

    def metrics(self) -> dict:
        n_new = int(self.stats[_NEW])
        occupied = n_new - int(self.stats[_HAS_ZERO])
        return {
            "structure": self.kind,
            "n_capacity": self.n_capacity,
            "m": math.nan,
            "k": math.nan,
            "n_inserts": int(self.stats[_INSERTS]),
            "n_new": n_new,
            "bytes": self.slots.nbytes,
            "bytes_min": n_new * self.slots.itemsize,
            "fill": math.nan,
            "fpr_theoretical": math.nan,
            "slots": len(self.slots),
            "load": occupied / len(self.slots),
        }


def make_structure(kind: str, n: int, fpr: float, config: dict) -> BloomFilter | ExactSet:
    """kind — "bloom" или "exact"; fpr для exact игнорируется, load_factor — из конфига."""
    if kind == "bloom":
        return BloomFilter(n, fpr)
    if kind == "exact":
        return ExactSet(n, config["extra_features"]["exact_structure"]["load_factor"])
    raise ValueError(f"structure = {kind!r}: поддерживаются {STRUCTURE_KINDS}")
