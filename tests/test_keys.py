"""Ключи сущностей и связок (04_entities_eda, §1; бэклог bloom, задача 1).

Состав ключей, разделитель и маркер «не определен» читаются из конфигов.
Эталон — функции ключей из ноутбука 04 (§1.1, §1.2), перенесенные дословно и
применяемые к независимо загруженным сырым данным, а не к таблице пайплайна.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.keys import build_keys, key_columns

CONFIGS_DIR = Path("configs")
EXACT_CONFIG = load_experiment_config(CONFIGS_DIR / "exact.yaml")
EXTRA = EXACT_CONFIG["extra_features"]
SEP = EXTRA["key_separator"]
ND = EXTRA["key_undefined"]

# Правило 8: bloom и exact отличаются только структурой и ее параметрами.
STRUCTURE_ONLY_FIELDS = {"structure", "fpr_f", "fpr_s", "runs"}


def _config_with_keys(keys: dict) -> dict:
    return {"extra_features": {"key_separator": SEP, "key_undefined": ND, "keys": keys}}


def _synthetic_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "card1": pd.Series([1234, 1234, 5678, 42], dtype="int64"),
            "addr1": [315.0, np.nan, 330.0, 204.0],
            "D1Norm": [13.0, 5.0, -1.0, np.nan],
            "P_emaildomain": pd.Series(["gmail.com", "", None, "yahoo.com"], dtype=object),
            "DeviceInfo": pd.Series(["iOS Device", "Windows", None, "Trident/7.0"], dtype="str"),
            "id_31": pd.Series(["mobile safari 11.0", "chrome 62.0", "chrome 62.0", "ie 11.0"], dtype="str"),
            "id_33": pd.Series(["1334x750", "1920x1080", "1920x1080", "1280x800"], dtype="str"),
        }
    )


# ---------------------------------------------------------------------
# Синтетика
# ---------------------------------------------------------------------


def test_keys_on_synthetic_rows():
    keys = build_keys(_synthetic_df(), EXACT_CONFIG)
    assert list(keys.columns) == key_columns(EXACT_CONFIG)

    expected = {
        "cid": ["1234", "1234", "5678", "42"],
        "caid": [f"1234{SEP}315", ND, f"5678{SEP}330", f"42{SEP}204"],
        "uid": [f"1234{SEP}315{SEP}13", ND, f"5678{SEP}330{SEP}-1", ND],
        "device_id": [
            f"iOS Device{SEP}mobile safari 11.0{SEP}1334x750",
            f"Windows{SEP}chrome 62.0{SEP}1920x1080",
            ND,
            f"Trident/7.0{SEP}ie 11.0{SEP}1280x800",
        ],
        "cid_email": [f"1234{SEP}gmail.com", ND, ND, f"42{SEP}yahoo.com"],
        "cid_dev": [
            f"1234{SEP}iOS Device{SEP}mobile safari 11.0{SEP}1334x750",
            f"1234{SEP}Windows{SEP}chrome 62.0{SEP}1920x1080",
            ND,
            f"42{SEP}Trident/7.0{SEP}ie 11.0{SEP}1280x800",
        ],
        "caid_dev": [
            f"1234{SEP}315{SEP}iOS Device{SEP}mobile safari 11.0{SEP}1334x750",
            ND,
            ND,
            f"42{SEP}204{SEP}Trident/7.0{SEP}ie 11.0{SEP}1280x800",
        ],
        "uid_dev": [f"1234{SEP}315{SEP}13{SEP}iOS Device{SEP}mobile safari 11.0{SEP}1334x750", ND, ND, ND],
    }
    for name, values in expected.items():
        assert keys[name].tolist() == values, name


def test_keys_preserve_index():
    df = _synthetic_df()
    df.index = [10, 20, 30, 40]
    assert list(build_keys(df, EXACT_CONFIG).index) == [10, 20, 30, 40]


@pytest.mark.parametrize("extra_features", [{}, {"keys": {}}, None])
def test_no_keys_is_noop(extra_features):
    df = _synthetic_df()
    keys = build_keys(df, {"extra_features": extra_features})
    assert keys.empty and keys.index.equals(df.index)
    assert key_columns({"extra_features": extra_features}) == []


def test_fractional_numeric_component_raises():
    df = pd.DataFrame({"card1": [1.0, 2.5]})
    with pytest.raises(ValueError, match="нецелые"):
        build_keys(df, _config_with_keys({"cid": ["card1"]}))


def test_categorical_component_raises():
    df = pd.DataFrame({"card1": pd.Series(["1", "2"], dtype="category")})
    with pytest.raises(ValueError, match="category"):
        build_keys(df, _config_with_keys({"cid": ["card1"]}))


def test_separator_inside_value_raises():
    df = pd.DataFrame({"DeviceInfo": pd.Series([f"a{SEP}b"], dtype=object)})
    with pytest.raises(ValueError, match="разделитель"):
        build_keys(df, _config_with_keys({"device_id": ["DeviceInfo"]}))


def test_unknown_component_raises():
    df = pd.DataFrame({"card1": [1]})
    with pytest.raises(ValueError, match="не найден"):
        build_keys(df, _config_with_keys({"cid": ["card_unknown"]}))


def test_forward_key_reference_raises():
    df = pd.DataFrame({"card1": [1], "addr1": [2.0]})
    with pytest.raises(ValueError, match="объявлен позже"):
        build_keys(df, _config_with_keys({"caid": ["cid", "addr1"], "cid": ["card1"]}))


# ---------------------------------------------------------------------
# Конфиги: ключи и все параметры, кроме структуры, идентичны (правило 8)
# ---------------------------------------------------------------------


def _filter_experiment_configs() -> list[Path]:
    paths = []
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if "extends" in raw and raw.get("extra_features"):
            paths.append(path)
    return paths


FILTER_EXPERIMENT_CONFIGS = _filter_experiment_configs()


def test_filter_experiment_configs_found():
    assert FILTER_EXPERIMENT_CONFIGS, "не найдено ни одного конфига bloom/exact"


@pytest.mark.parametrize("config_path", FILTER_EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_bloom_exact_extra_features_identical(config_path):
    def strip(extra: dict) -> dict:
        return {k: v for k, v in extra.items() if k not in STRUCTURE_ONLY_FIELDS}

    extra = load_experiment_config(config_path)["extra_features"]
    assert strip(extra) == strip(EXTRA), f"[{config_path.stem}] extra_features отличается от exact не только структурой"


# ---------------------------------------------------------------------
# Сверка с эталоном 04 на реальных данных
# ---------------------------------------------------------------------

# 04_entities_eda, ячейки 11 и 17 — дословно.


def get_cid(card1):  # card1-id
    if np.isnan(card1):
        return "ND"
    return f"{int(card1)}"


def get_caid(card1, addr1):  # card1-addr1-id
    if np.isnan(card1) or np.isnan(addr1):
        return "ND"
    return f"{int(card1)}|{int(addr1)}"


def get_uid(card1, addr1, d1_norm):  # card1-addr1-d1_norm-id
    if np.isnan(card1) or np.isnan(addr1) or np.isnan(d1_norm):
        return "ND"
    return f"{int(card1)}|{int(addr1)}|{int(d1_norm)}"


def get_device_id(device_info, id_31, id_33):  # DeviceInfo-id_31-id_33-id
    if pd.isna(device_info) or pd.isna(id_31) or pd.isna(id_33):
        return "ND"
    return f"{device_info}|{id_31}|{id_33}"


def get_pair(base_key, ctx):
    if base_key == "ND" or pd.isna(ctx) or ctx == "ND":
        return "ND"
    return f"{base_key}|{ctx}"


def _notebook_keys(split: str) -> pd.DataFrame:
    """Сырые csv → ключи по 04 §1 (ячейки 3–5, 10–12, 17, 19), независимо от src/."""
    paths = EXACT_CONFIG["paths"]
    tr = pd.read_csv(
        paths[f"{split}_transaction"],
        usecols=["TransactionID", "TransactionDT", "card1", "addr1", "D1", "P_emaildomain"],
    )
    ident = pd.read_csv(
        paths[f"{split}_identity"],
        usecols=lambda c: c.replace("-", "_") in {"TransactionID", "DeviceInfo", "id_31", "id_33"},
    )
    ident = ident.rename(columns=lambda c: c.replace("id-", "id_", 1) if c.startswith("id-") else c)
    df = tr.merge(ident, on="TransactionID", how="left")

    df["TransactionDay"] = df["TransactionDT"] // 86400
    df["D1Norm"] = df["D1"] - df["TransactionDay"]
    df["cid"] = [get_cid(c) for c in df.card1]
    df["caid"] = [get_caid(c, a) for c, a in zip(df.card1, df.addr1)]
    df["uid"] = [get_uid(c, a, d) for c, a, d in zip(df.card1, df.addr1, df.D1Norm)]
    df["device_id"] = [get_device_id(d, b, s) for d, b, s in zip(df.DeviceInfo, df.id_31, df.id_33)]
    contexts = {"email": "P_emaildomain", "dev": "device_id"}
    for base in ("cid", "caid", "uid"):
        for cname, ccol in contexts.items():
            df[f"{base}_{cname}"] = [get_pair(b, c) for b, c in zip(df[base], df[ccol])]
    return df.set_index("TransactionID")


@pytest.mark.parametrize("split", ["train", "test"])
def test_keys_match_notebook_04(split):
    path = Path(EXACT_CONFIG["paths"][f"{split}_transaction"])
    if not path.exists():
        pytest.skip(f"{path} отсутствует — данные в data/ не версионируются (CLAUDE.md)")

    df = build_candidate_features(sort_by_transaction_dt(load_split(EXACT_CONFIG, split)), EXACT_CONFIG)
    keys = build_keys(df, EXACT_CONFIG).set_index(df["TransactionID"])
    reference = _notebook_keys(split).loc[keys.index]

    for name in key_columns(EXACT_CONFIG):
        mismatch = keys[name].to_numpy(dtype=object) != reference[name].to_numpy(dtype=object)
        assert not mismatch.any(), (
            f"[{split}] {name}: {int(mismatch.sum())} расхождений с 04, "
            f"пример: {keys[name][mismatch].iloc[0]!r} vs {reference[name][mismatch].iloc[0]!r}"
        )
