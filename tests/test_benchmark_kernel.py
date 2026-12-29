"""Ядро прохода bloom без теневой структуры (src/run_benchmark.py, бэклог bloom, задача 9).

Сам бенчмарк в тесты не входит. Проверяется только, что _bloom_only_pass — тот же проход,
что _bloom_pass пайплайна без теневой точной структуры: ответы и состояние фильтра совпадают
бит в бит. Синтетика — настоящие хеши src/hashing.py, ключи повторяются, часть не определена;
ε — fpr_grid из configs/benchmark.yaml."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, load_experiment_config
from src.filter_pass import _bloom_pass, _release_positions
from src.hashing import filter_seed, hash_keys
from src.run_benchmark import _bloom_only_pass
from src.structures import BloomFilter, ExactSet

CONFIGS_DIR = Path("configs")
BENCH = load_config(CONFIGS_DIR / "benchmark.yaml")
EXP_CONFIG = load_experiment_config(CONFIGS_DIR / BENCH["experiment_config"])
EXTRA = EXP_CONFIG["extra_features"]
ND = EXTRA["key_undefined"]
LOAD_FACTOR = EXTRA["exact_structure"]["load_factor"]

N_ROWS = 20_000
N_KEYS = 3_000
CAPACITY = 1_000     # меньше числа различных ключей — фильтр переполнен, ложные срабатывания есть
ND_EVERY = 7
N_BLOCKS = 5


def _stream():
    rng = np.random.default_rng(EXP_CONFIG["seed"])
    ids = rng.integers(0, N_KEYS, N_ROWS)
    keys = pd.Series([ND if i % ND_EVERY == 0 else f"k{v}" for i, v in enumerate(ids)])
    h1, h2, defined = hash_keys(keys, filter_seed("S", "uid", EXP_CONFIG), ND)
    month_block = np.repeat(np.arange(N_BLOCKS), N_ROWS // N_BLOCKS).astype(np.int64)
    return h1, h2, defined, month_block


@pytest.mark.parametrize("eps", BENCH["fpr_grid"])
@pytest.mark.parametrize("delayed", [False, True], ids=["instant", "block_delay"])
def test_bloom_only_pass_matches_pipeline_bloom_pass(eps, delayed):
    h1, h2, defined, month_block = _stream()
    eval_start = N_ROWS * (N_BLOCKS - 1) // N_BLOCKS
    insert_rows, release = _release_positions(defined, month_block, eval_start, delayed=delayed)

    ref, shadow = BloomFilter(CAPACITY, eps), ExactSet(N_KEYS, LOAD_FACTOR)
    ref_answers, truth = np.zeros(N_ROWS, dtype=bool), np.zeros(N_ROWS, dtype=bool)
    _bloom_pass(ref.bits, ref.m, ref.k, ref.stats, shadow.slots, shadow.stats,
                h1, h2, defined, insert_rows, release, ref_answers, truth)

    got = BloomFilter(CAPACITY, eps)
    answers = np.zeros(N_ROWS, dtype=bool)
    _bloom_only_pass(got.bits, got.m, got.k, got.stats, h1, h2, defined, insert_rows, release, answers)

    assert np.array_equal(answers, ref_answers)
    assert np.array_equal(got.bits, ref.bits)
    assert np.array_equal(got.stats, ref.stats)
    assert (ref_answers & ~truth).any(), "нет ложных срабатываний — тест не различает bloom и exact"
