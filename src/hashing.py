"""Хеши ключей фильтров (04_entities_eda, §9.1; бэклог bloom, задача 2).

Для каждого фильтра (семейство × ключ из extra_features.filters): MurmurHash3 x64_128
от UTF-8 ключа с seed фильтра → h1, h2 (uint64; h2 принудительно нечетный) + маска
определенности. Seed фильтра — mmh3 от строки hashing.seed_template с глобальным seed.

Хеши не зависят от ε и сплита: считаются один раз на часть данных (train / test)
и кешируются в paths.cache_dir. Кеш общий для bloom и exact (правило 8). Встроенный
hash() запрещен — он рандомизируется между запусками интерпретатора."""

import hashlib
import importlib.metadata
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import mmh3
import numpy as np
import pandas as pd

from src.keys import build_keys

_SUPPORTED_ALGORITHM = "murmurhash3_x64_128"
_PARTS = ("train", "test")
_FINGERPRINT_CHARS = 16

FilterArrays = tuple[np.ndarray, np.ndarray, np.ndarray]  # h1, h2, defined


@dataclass
class FilterHashes:
    transaction_id: np.ndarray
    filters: dict[tuple[str, str], FilterArrays]


def filter_names(config: dict) -> list[tuple[str, str]]:
    filters = config["extra_features"]["filters"]
    return [(family, key) for family, keys in filters.items() for key in keys]


def _filter_keys(config: dict) -> list[str]:
    """Ключи, над которыми есть хотя бы один фильтр, в порядке filter_names."""
    return list(dict.fromkeys(key for _, key in filter_names(config)))


def _check_hashing(config: dict) -> None:
    hashing = config["extra_features"]["hashing"]
    if hashing["algorithm"] != _SUPPORTED_ALGORITHM:
        raise ValueError(f"hashing.algorithm = {hashing['algorithm']!r}: реализован только {_SUPPORTED_ALGORITHM!r}")
    if hashing["per_filter_seed"] is not True:
        raise ValueError("hashing.per_filter_seed: реализован только режим с собственным seed фильтра (04 §9.1)")


def filter_seed(family: str, key: str, config: dict) -> int:
    template = config["extra_features"]["hashing"]["seed_template"]
    return mmh3.hash(template.format(family=family, key=key), seed=config["seed"], signed=False)


def hash_keys(keys: pd.Series, seed: int, undefined: str) -> FilterArrays:
    """h1, h2 — младшая и старшая половины MurmurHash3 x64_128 от UTF-8 ключа; h2 |= 1.
    На строках с неопределенным ключом h1 = h2 = 0, defined = False."""
    defined = (keys != undefined).to_numpy(dtype=bool)
    codes, uniques = pd.factorize(keys, sort=False)

    pairs = [mmh3.hash64(k.encode("utf-8"), seed, x64arch=True, signed=False) for k in uniques]
    h1_uniques = np.fromiter((p[0] for p in pairs), dtype=np.uint64, count=len(pairs))
    h2_uniques = np.fromiter((p[1] for p in pairs), dtype=np.uint64, count=len(pairs)) | np.uint64(1)

    h1 = np.where(defined, h1_uniques[codes], np.uint64(0)).astype(np.uint64)
    h2 = np.where(defined, h2_uniques[codes], np.uint64(0)).astype(np.uint64)
    return h1, h2, defined


def hashes_fingerprint(config: dict) -> str:
    """Все, от чего зависят хеши при тех же данных. У bloom и exact совпадает."""
    extra = config["extra_features"]
    payload = {
        "seed": config["seed"],
        "hashing": extra["hashing"],
        "key_separator": extra["key_separator"],
        "key_undefined": extra["key_undefined"],
        "keys": extra["keys"],
        "filters": extra["filters"],
        "mmh3": importlib.metadata.version("mmh3"),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def keys_digest(keys: pd.DataFrame, config: dict) -> str:
    """sha256 значений ключей фильтров: ловит изменения слоя 1 при тех же конфиге и TransactionID."""
    digest = hashlib.sha256()
    for name in _filter_keys(config):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update("\0".join(keys[name].tolist()).encode("utf-8") + b"\0\0")
    return digest.hexdigest()


def _hash_filters(keys: pd.DataFrame, config: dict) -> dict[tuple[str, str], FilterArrays]:
    _check_hashing(config)
    undefined = config["extra_features"]["key_undefined"]
    return {
        (family, key): hash_keys(keys[key], filter_seed(family, key, config), undefined)
        for family, key in filter_names(config)
    }


def build_filter_hashes(df: pd.DataFrame, config: dict) -> FilterHashes:
    keys = build_keys(df, config)
    return FilterHashes(df["TransactionID"].to_numpy(), _hash_filters(keys, config))


def cache_path(config: dict, part: str) -> Path:
    if part not in _PARTS:
        raise ValueError(f"part must be one of {_PARTS}, got {part!r}")
    fingerprint = hashes_fingerprint(config)[:_FINGERPRINT_CHARS]
    return Path(config["paths"]["cache_dir"]) / f"hashes_{part}_{fingerprint}.npz"


def _array_name(family: str, key: str, field: str) -> str:
    return f"{family}__{key}__{field}"


def _save(path: Path, hashes: FilterHashes, digest: str) -> None:
    arrays = {"transaction_id": hashes.transaction_id, "keys_digest": np.array(digest)}
    for (family, key), (h1, h2, defined) in hashes.filters.items():
        arrays[_array_name(family, key, "h1")] = h1
        arrays[_array_name(family, key, "h2")] = h2
        arrays[_array_name(family, key, "defined")] = defined

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _load(path: Path, config: dict) -> tuple[FilterHashes, str]:
    with np.load(path) as data:
        filters = {
            (family, key): tuple(data[_array_name(family, key, field)] for field in ("h1", "h2", "defined"))
            for family, key in filter_names(config)
        }
        return FilterHashes(data["transaction_id"], filters), str(data["keys_digest"])


def load_or_build_hashes(df: pd.DataFrame, config: dict, part: str) -> FilterHashes:
    """Хеши части данных (train / test) в порядке строк df. Кеш принимается, только если
    совпадают TransactionID (поэлементно) и дайджест значений ключей; иначе — пересчет."""
    path = cache_path(config, part)
    keys = build_keys(df, config)
    digest = keys_digest(keys, config)
    transaction_id = df["TransactionID"].to_numpy()

    if path.exists():
        cached, cached_digest = _load(path, config)
        if not np.array_equal(cached.transaction_id, transaction_id):
            warnings.warn(f"{path}: TransactionID не совпадают с данными — кеш пересчитывается")
        elif cached_digest != digest:
            warnings.warn(f"{path}: значения ключей изменились (слой 1) — кеш пересчитывается")
        else:
            return cached

    hashes = FilterHashes(transaction_id, _hash_filters(keys, config))
    _save(path, hashes, digest)
    return hashes
