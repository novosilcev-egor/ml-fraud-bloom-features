"""Эксперимент filter_update: диагностика механизма (бэклог update, задача U4; методика —
notebooks/06_filter_update_setup.ipynb, §3.2 «Диагностика»).

Для каждого эксперимента (bloom@1%, exact), модели и блока считается доля фрода среди строк
с признаком = значению из diagnostics.conditions (bl_uid = 0, wl_uid = 1); строки с NaN в признаке
не учитываются. Роли блоков модели (колонка mode):

* train   — каждый блок обучающей части модели, ее обычный проход (с блочной задержкой);
* valid   — valid-блок модели, тот же обычный проход (режимы на нем совпадают, 06 §3.1);
* frozen  — блоки пар модели, продленный проход модели (F — метки ее обучающей части);
* updated — те же блоки, обычный проход фолда updated_pass пары (F — метки блоков до оцениваемого).

Для каждой группы — число строк n_<g>, фрода n_fraud_<g>, доля фрода среди строк группы fraud_rate_<g> и
доля всего фрода блока, попавшая в группу, fraud_share_<g> = n_fraud_<g> / n_fraud (задача U5; колонки
fraud_share_* — в конце таблицы).

Модели не загружаются: нужны только признаки проходов. Проходы — функции src/run_filter_update.py (U3),
в памяти; обычные проходы сверяются с сохраненными filters_<split>.csv, у продленных — счетчики F;
файлы прогонов не перезаписываются. Самопроверка: на блоках до valid-блока включительно признаки
диагностики продленного прохода совпадают с обычным бит в бит.

Все параметры — configs/filter_update.yaml (diagnostics, experiments, pairs, frozen_pass, out_dir).
Выход: out_dir/diagnostics.csv и out_dir/diagnostics_meta.json (строка в experiments.md не пишется)."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src import run_filter_update as fu
from src.filter_pass import FilterPass
from src.pipeline import _base_config_path, _git_commit_hash, _git_hash_object, _peak_memory_bytes

TRAIN, VALID = "train", "valid"
DIAG_META_OUT = "diagnostics_meta.json"
SHARE_PREFIX = "fraud_share_"

BASE_COLUMNS = (
    "experiment", "run_id", "model", "train_blocks", "valid_block", "block", "blocks_after_train",
    "mode", "pass_split", "pass_end_block", "n_rows", "n_fraud", "fraud_rate",
)

Condition = dict
Row = dict


# ---------------------------------------------------------------------
# Конфиг
# ---------------------------------------------------------------------


def conditions_of(update_cfg: dict) -> list[Condition]:
    diag = update_cfg.get("diagnostics")
    if not diag or not diag.get("conditions"):
        raise ValueError("filter_update.yaml: нет diagnostics.conditions")
    return diag["conditions"]


def check_conditions(conditions: list[Condition], config: dict, run_id: str) -> None:
    declared = set(config["extra_features"]["features"])
    missing = [c["feature"] for c in conditions if c["feature"] not in declared]
    if missing:
        raise ValueError(f"{run_id}: признаков диагностики {missing} нет в extra_features.features")


def condition_tag(cond: Condition) -> str:
    return f"{cond['feature']}_{cond['value']}"


def diag_columns(conditions: list[Condition]) -> list[str]:
    cols = list(BASE_COLUMNS)
    for c in conditions:
        t = condition_tag(c)
        cols += [f"n_{t}", f"n_fraud_{t}", f"fraud_rate_{t}"]
    cols += [f"{SHARE_PREFIX}{condition_tag(c)}" for c in conditions]   # U5: в конце, прежние колонки не сдвигаются
    return cols


# ---------------------------------------------------------------------
# Раскладка строк: (блок, режим, сплит прохода, end_block прохода)
# ---------------------------------------------------------------------


def diag_layout(model: str, pairs: list[dict], blocks: fu.FoldBlocks, end_block: int) -> list[tuple[int, str, str, int | None]]:
    """Блоки обучающей части и valid-блок — обычный проход модели; блоки пар модели — режимы 06 §2."""
    last_train, own_valid = blocks[model]
    rows = [(b, TRAIN, model, None) for b in range(last_train + 1)]
    rows.append((own_valid, VALID, model, None))
    for pair in pairs:
        if pair["model"] != model:
            continue
        for mode in fu.MODES:
            split, pass_end = fu.mode_pass_spec(pair, mode, end_block)
            rows.append((int(pair["block"]), mode, split, pass_end))
    return rows


# ---------------------------------------------------------------------
# Доли фрода
# ---------------------------------------------------------------------


def group_rates(values: np.ndarray, y: np.ndarray, conditions: list[Condition], features: list[str]) -> Row:
    """values — признаки строк блока (колонки features), y — метки. NaN в признаке не входит в группу.
    fraud_share_<g> — доля всего фрода блока, попавшая в группу (NaN, если фрода в блоке нет)."""
    out = {}
    n_fraud_block = int((y == 1).sum())
    for c in conditions:
        col = values[:, features.index(c["feature"])]
        in_group = ~np.isnan(col) & (col == c["value"])
        n, n_fraud = int(in_group.sum()), int((y[in_group] == 1).sum())
        t = condition_tag(c)
        out[f"n_{t}"], out[f"n_fraud_{t}"] = n, n_fraud
        out[f"fraud_rate_{t}"] = n_fraud / n if n else np.nan
        out[f"{SHARE_PREFIX}{t}"] = n_fraud / n_fraud_block if n_fraud_block else np.nan
    return out


def _cond_features(result: FilterPass, conditions: list[Condition]) -> tuple[np.ndarray, list[str]]:
    features = [c["feature"] for c in conditions]
    return result.features[features].to_numpy(dtype=np.float64), features


def check_extended_matches_normal(
    ctx: fu.ExperimentContext, model: str, normal: FilterPass, extended: FilterPass, conditions: list[Condition]
) -> None:
    """Признаки диагностики продленного прохода на блоках ≤ valid-блока модели = обычный проход (U2)."""
    _, own_valid = ctx.blocks[model]
    pos = np.flatnonzero(ctx.stream.month_block[: ctx.stream.n_train] <= own_valid)
    a, _ = _cond_features(normal, conditions)
    b, _ = _cond_features(extended, conditions)
    if not np.array_equal(a[pos], b[pos], equal_nan=True):
        raise AssertionError(f"[{ctx.run_id} / {model}] продленный проход до valid-блока не совпадает с обычным")


# ---------------------------------------------------------------------
# Эксперимент
# ---------------------------------------------------------------------


def diagnose_experiment(ctx: fu.ExperimentContext, update_cfg: dict) -> tuple[pd.DataFrame, dict]:
    conditions = conditions_of(update_cfg)
    check_conditions(conditions, ctx.config, ctx.run_id)
    end_block = fu.end_block_of(update_cfg)
    models = update_cfg["experiments"][ctx.name]["models"]
    pairs = update_cfg["pairs"]
    fu.check_pairs(pairs, ctx.blocks, end_block, models)

    passes: dict[tuple[str, int | None], FilterPass] = {}
    pass_seconds: dict[str, float] = {}

    def get_pass(split: str, pass_end: int | None) -> FilterPass:
        key = (split, pass_end)
        if key not in passes:
            t0 = time.perf_counter()
            passes[key] = fu.run_split_pass(ctx.stream, ctx.splits[split], ctx.config, pass_end)
            pass_seconds[f"{split}@{pass_end if pass_end is not None else 'valid'}"] = time.perf_counter() - t0
            fu._check_pass_against_saved(ctx, split, pass_end, passes[key])
        return passes[key]

    rows = []
    for model in models:
        last_train, own_valid = ctx.blocks[model]
        check_extended_matches_normal(ctx, model, get_pass(model, None), get_pass(model, end_block), conditions)
        for block, mode, split, pass_end in diag_layout(model, pairs, ctx.blocks, end_block):
            result = get_pass(split, pass_end)
            pos = fu.block_positions(ctx.stream, block)
            if pos.max() >= next(iter(result.answers.values())).shape[0]:
                raise ValueError(f"[{ctx.run_id} / {model} / блок {block}] строки за концом прохода {split}")
            values, features = _cond_features(result, conditions)
            y = ctx.y[pos]
            n_fraud = int((y == 1).sum())
            rows.append({
                "experiment": ctx.name, "run_id": ctx.run_id, "model": model,
                "train_blocks": f"0-{last_train}", "valid_block": own_valid, "block": block,
                "blocks_after_train": block - last_train, "mode": mode, "pass_split": split,
                "pass_end_block": pass_end if pass_end is not None else ctx.blocks[split][1],
                "n_rows": int(pos.size), "n_fraud": n_fraud, "fraud_rate": n_fraud / pos.size,
                **group_rates(values[pos], y, conditions, features),
            })
            print(f"[{ctx.name} / {model} / блок {block} / {mode}] {split}")

    info = {
        "run_id": ctx.run_id,
        "fold_blocks": {s: {"last_train_block": a, "valid_block": b} for s, (a, b) in ctx.blocks.items()},
        "passes_checked_against_saved": sorted(pass_seconds),
        "pass_seconds": pass_seconds,
    }
    return pd.DataFrame(rows, columns=diag_columns(conditions)), info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default=str(fu.DEFAULT_CONFIG_PATH))
    args = parser.parse_args()
    t_start = time.perf_counter()
    config_path = Path(args.config)
    update_cfg = fu.load_update_config(config_path)
    conditions_of(update_cfg)

    names = list(update_cfg["experiments"])
    configs = {n: fu.experiment_config(update_cfg["experiments"][n]["run_id"]) for n in names}
    frames = fu.load_frames(configs[names[0]][0])   # базовые блоки конфигов идентичны (правило 2)

    tables, infos = [], {}
    for name in names:
        ctx = fu.experiment_context(name, update_cfg, frames)
        table, info = diagnose_experiment(ctx, update_cfg)
        tables.append(table)
        infos[name] = {**info, "config_path": str(configs[name][1]), "config_git": _git_hash_object(configs[name][1])}
        del ctx

    out_dir = Path(update_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / update_cfg["diagnostics"]["out"]
    pd.concat(tables, ignore_index=True).to_csv(out_path, index=False)

    meta = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "git_commit": _git_commit_hash(),
        "git_dirty": fu._git_dirty(),
        "config_path": str(config_path),
        "config_git": _git_hash_object(config_path),
        "base_config_git": _git_hash_object(_base_config_path(configs[names[0]][1])),
        "diagnostics": update_cfg["diagnostics"],
        "end_block": fu.end_block_of(update_cfg),
        "pairs": update_cfg["pairs"],
        "experiments": infos,
        "total_seconds": time.perf_counter() - t_start,
        "peak_memory_bytes": _peak_memory_bytes(),
        "outputs": [str(out_path)],
    }
    (out_dir / DIAG_META_OUT).write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"-> {out_path}, {out_dir / DIAG_META_OUT}")


if __name__ == "__main__":
    main()
