"""Эксперимент filter_update: оценка сохраненных моделей фолдов по блокам (бэклог update, задача U3;
методика — notebooks/06_filter_update_setup.ipynb, §2, §3.1, §3.2).

Модели фолдов CV прогонов bloom@1% и exact загружаются и **не обучаются**: каждая оценивается
на блоках после своего valid-блока в двух режимах черного списка F (06 §2):

* «заморожен» (frozen) — проход фолда, на котором обучена модель, продленный до frozen_pass.end_block
  (задача U2): F содержит только метки обучающей части модели;
* «обновляется» (updated) — обычный проход фолда, для которого оцениваемый блок валидационный:
  F содержит метки всех блоков до оцениваемого (с блочной задержкой).

Проходы повторяются по потоку prepare_filter_stream (кеш хешей тот же, что у прогонов) в памяти:
filters_<split>.csv и модели прогонов не перезаписываются, обычные проходы сверяются с сохраненными
счетчиками. Эталоны «переобучения» bloom@1% и baseline — готовые AUC из reference.auc_csv
(модели baseline не загружаются).

Все параметры — configs/filter_update.yaml. Выход (out_dir):
* auc_by_block.csv — эксперимент × модель × блок × режим: AUC, число строк и фрода на блоке;
* hypotheses.csv — пара сравнения × метрики гипотез 06 §3.2 (без вердиктов);
* meta.json — дата, git, конфиги, run_id и sha256 моделей, самопроверки, время и память.
Строка в reports/experiments.md не пишется — обучения нет (CLAUDE.md, правило 6)."""

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from src.config import load_config, load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_features import FilterStream, pipeline_splits, prepare_filter_stream, stream_masks
from src.filter_pass import FilterPass, run_filter_pass
from src.fpr_check import check_against_saved
from src.matrix import attach_filter_features, build_matrix
from src.pipeline import _base_config_path, _git_commit_hash, _git_hash_object, _peak_memory_bytes
from src.run_fpr_check import CONFIGS_DIR, experiment_of

DEFAULT_CONFIG_PATH = Path("configs/filter_update.yaml")
FROZEN, UPDATED = "frozen", "updated"
MODES = (FROZEN, UPDATED)
CV_PREFIX = "cv_fold_"
AUC_PREFIX = "auc_"
AUC_OUT, HYPOTHESES_OUT, META_OUT = "auc_by_block.csv", "hypotheses.csv", "meta.json"
F_COUNTERS = ("n_inserts", "n_new")   # счетчики F, не зависящие от длины прохода

AUC_COLUMNS = (
    "experiment", "run_id", "model", "train_blocks", "valid_block", "block", "blocks_after_train",
    "mode", "pass_split", "pass_end_block", "auc", "n_rows", "n_fraud",
)

Pair = dict
FoldBlocks = dict[str, tuple[int, int]]   # сплит → (последний блок обучающей части, valid-блок)


# ---------------------------------------------------------------------
# Конфиг и пары сравнения
# ---------------------------------------------------------------------


def load_update_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    cfg = load_config(path)
    required = {"frozen_pass", "experiments", "main_experiment", "reference", "pairs", "out_dir"}
    missing = required - set(cfg)
    if missing:
        raise ValueError(f"{path}: нет ключей {sorted(missing)}")
    if cfg["main_experiment"] not in cfg["experiments"]:
        raise ValueError(f"main_experiment = {cfg['main_experiment']!r} нет в experiments")
    return cfg


def end_block_of(update_cfg: dict) -> int:
    return int(update_cfg["frozen_pass"]["end_block"])


def fold_blocks(stream: FilterStream, splits: dict) -> FoldBlocks:
    """Фолды CV: последний MonthBlock обучающей части и valid-блок (valid — ровно один блок)."""
    out = {}
    for split, (train_pos, eval_pos) in splits.items():
        if not split.startswith(CV_PREFIX):
            continue
        valid = np.unique(stream.month_block[eval_pos])
        if valid.size != 1:
            raise ValueError(f"{split}: valid-часть не один MonthBlock: {valid.tolist()}")
        out[split] = (int(stream.month_block[train_pos].max()), int(valid[0]))
    return out


def check_pairs(pairs: list[Pair], blocks: FoldBlocks, end_block: int, models: list[str]) -> None:
    """Роли моделей (06 §3.1): модель оценивается в сравнении режимов только на блоках после
    своего valid-блока (не на обучающей части и не на valid-блоке); проход «обновляется» и эталон
    «переобучения» — фолды, у которых оцениваемый блок валидационный; блок покрыт продленным проходом."""
    seen = set()
    for pair in pairs:
        tag = f"пара {pair}"
        model, block = pair["model"], int(pair["block"])
        for role in ("model", "updated_pass", "retrain"):
            if pair[role] not in blocks:
                raise ValueError(f"{tag}: {role} = {pair[role]!r} — не фолд CV {sorted(blocks)}")
        if model not in models:
            raise ValueError(f"{tag}: модель {model!r} не загружается (experiments.*.models = {models})")
        last_train, own_valid = blocks[model]
        if block <= last_train:
            raise ValueError(f"{tag}: блок {block} — в обучающей части модели (блоки ≤ {last_train})")
        if block <= own_valid:
            raise ValueError(f"{tag}: блок {block} не позже valid-блока модели ({own_valid}) — режимы совпадают")
        for role in ("updated_pass", "retrain"):
            if blocks[pair[role]][1] != block:
                raise ValueError(f"{tag}: valid-блок {role} = {blocks[pair[role]][1]}, а оценивается блок {block}")
        if block > end_block:
            raise ValueError(f"{tag}: блок {block} за концом продленного прохода (frozen_pass.end_block = {end_block})")
        if (model, block) in seen:
            raise ValueError(f"{tag}: пара повторяется")
        seen.add((model, block))


def mode_pass_spec(pair: Pair, mode: str, end_block: int) -> tuple[str, int | None]:
    """Сплит прохода и его end_block для режима (06 §2)."""
    if mode == FROZEN:
        return pair["model"], end_block
    if mode == UPDATED:
        return pair["updated_pass"], None
    raise ValueError(f"режим {mode!r}: поддерживаются {list(MODES)}")


# ---------------------------------------------------------------------
# Проходы и матрицы
# ---------------------------------------------------------------------


def run_split_pass(stream: FilterStream, positions: tuple, config: dict, end_block: int | None) -> FilterPass:
    train_mask, eval_mask = stream_masks(stream, *positions)
    return run_filter_pass(
        stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities, config,
        end_block=end_block,
    )


def block_positions(stream: FilterStream, block: int) -> np.ndarray:
    """Позиции строк train с MonthBlock = block (оцениваемые строки)."""
    pos = np.flatnonzero(stream.month_block[: stream.n_train] == block)
    if pos.size == 0:
        raise ValueError(f"в train нет строк блока {block}")
    return pos


def block_matrix(
    X_base: pd.DataFrame, stream: FilterStream, result: FilterPass, positions: np.ndarray, config: dict
) -> pd.DataFrame:
    pass_end = next(iter(result.answers.values())).shape[0]
    if positions.max() >= pass_end:
        raise ValueError("строки блока за концом прохода: признаки фильтров не построены")
    index = stream.train_index[positions]
    features = result.features.iloc[positions].set_axis(index)
    return attach_filter_features(X_base.loc[index], features, config)


# ---------------------------------------------------------------------
# Модели: только загрузка и предсказание
# ---------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class LoadedModel:
    split: str
    path: Path
    sha256: str
    model: CatBoostClassifier
    tree_count: int


def load_model(run_dir: Path, split: str) -> LoadedModel:
    path = run_dir / f"model_{split}.cbm"
    model = CatBoostClassifier()
    model.load_model(str(path))
    assert model.is_fitted(), f"{path}: модель не обучена"
    return LoadedModel(split, path, file_sha256(path), model, int(model.tree_count_))


def assert_untouched(m: LoadedModel) -> None:
    """Модель не дообучалась и файл не перезаписан."""
    assert int(m.model.tree_count_) == m.tree_count, f"{m.path}: число деревьев изменилось"
    assert file_sha256(m.path) == m.sha256, f"{m.path}: файл модели изменился"


def predict_auc(m: LoadedModel, X: pd.DataFrame, y: np.ndarray, cat_features: list[str]) -> float:
    if list(X.columns) != list(m.model.feature_names_):
        raise ValueError(f"{m.path}: колонки матрицы не совпадают с признаками модели")
    expected_cat = [X.columns.get_loc(c) for c in cat_features]
    if sorted(m.model.get_cat_feature_indices()) != sorted(expected_cat):
        raise ValueError(f"{m.path}: категориальные признаки модели не совпадают с матрицей")
    preds = m.model.predict_proba(Pool(X, cat_features=cat_features))[:, 1]
    assert_untouched(m)
    return float(roc_auc_score(y, preds))


# ---------------------------------------------------------------------
# Эксперимент
# ---------------------------------------------------------------------


def load_frames(config: dict) -> dict[str, pd.DataFrame]:
    return {
        part: build_candidate_features(sort_by_transaction_dt(load_split(config, part)), config)
        for part in ("train", "test")
    }


def experiment_config(run_id: str) -> tuple[dict, Path]:
    path = CONFIGS_DIR / f"{experiment_of(run_id)}.yaml"
    return load_experiment_config(path), path


@dataclass
class ExperimentContext:
    """Все, что нужно для оценки одного эксперимента: поток, сплиты, базовая матрица."""
    name: str
    run_id: str
    config: dict
    run_dir: Path
    stream: FilterStream
    splits: dict
    blocks: FoldBlocks
    X_base: pd.DataFrame
    cat_features: list[str]
    y: np.ndarray            # метки train по позициям потока


def experiment_context(name: str, update_cfg: dict, frames: dict[str, pd.DataFrame]) -> ExperimentContext:
    run_id = update_cfg["experiments"][name]["run_id"]
    config, _ = experiment_config(run_id)
    if config["extra_features"].get("structure") is None:
        raise ValueError(f"{run_id}: без признаков на фильтрах — в filter_update не оценивается")
    stream = prepare_filter_stream(frames["train"], frames["test"], config)
    splits = pipeline_splits(frames["train"], stream, config)
    blocks = fold_blocks(stream, splits)
    X_base, cat_features = build_matrix(frames["train"], config)
    y = frames["train"][config["features"]["target"]].to_numpy(dtype=np.float64)
    return ExperimentContext(
        name, run_id, config, Path(config["paths"]["runs_dir"]) / run_id, stream, splits, blocks, X_base,
        cat_features, y,
    )


def _check_pass_against_saved(ctx: ExperimentContext, split: str, end_block: int | None, result: FilterPass) -> None:
    """Обычный проход — все сохраненные счетчики; продленный — счетчики F (F после обучающей части не меняется)."""
    saved = pd.read_csv(ctx.run_dir / f"filters_{split}.csv")
    if end_block is None:
        check_against_saved(result.metrics, saved, split)
        return
    got, exp = result.metrics.set_index("filter"), saved.set_index("filter")
    for name in got.index[got["family"] == "F"]:
        for c in F_COUNTERS:
            if got.at[name, c] != exp.at[name, c]:
                raise ValueError(f"[{split} → блок {end_block}] {name}.{c}: {got.at[name, c]} != {exp.at[name, c]}")


def evaluate_experiment(ctx: ExperimentContext, update_cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Строки auc_by_block для эксперимента и служебная информация для meta.json."""
    end_block = end_block_of(update_cfg)
    models_cfg = update_cfg["experiments"][ctx.name]["models"]
    pairs = update_cfg["pairs"]
    check_pairs(pairs, ctx.blocks, end_block, models_cfg)

    models = {split: load_model(ctx.run_dir, split) for split in models_cfg}
    saved_cv = {f"{CV_PREFIX}{f['fold']}": f["auc"] for f in json.loads((ctx.run_dir / "metrics.json").read_text())["cv"]["folds"]}
    auc_table = reference_aucs(update_cfg)

    passes: dict[tuple[str, int | None], FilterPass] = {}
    pass_seconds: dict[str, float] = {}

    def get_pass(split: str, pass_end: int | None) -> FilterPass:
        key = (split, pass_end)
        if key not in passes:
            t0 = time.perf_counter()
            passes[key] = run_split_pass(ctx.stream, ctx.splits[split], ctx.config, pass_end)
            pass_seconds[f"{split}@{pass_end if pass_end is not None else 'valid'}"] = time.perf_counter() - t0
            _check_pass_against_saved(ctx, split, pass_end, passes[key])
        return passes[key]

    t_pred = 0.0

    def auc_on(m: LoadedModel, result: FilterPass, block: int) -> tuple[float, int, int]:
        nonlocal t_pred
        pos = block_positions(ctx.stream, block)
        assert (ctx.stream.month_block[pos] == block).all()
        X = block_matrix(ctx.X_base, ctx.stream, result, pos, ctx.config)
        t0 = time.perf_counter()
        auc = predict_auc(m, X, ctx.y[pos], ctx.cat_features)
        t_pred += time.perf_counter() - t0
        return auc, int(pos.size), int((ctx.y[pos] == 1).sum())

    # самопроверка: на своем valid-блоке продленный проход дает AUC прогона (регрессия U1/U2)
    self_check = {}
    for split, m in models.items():
        auc, _, _ = auc_on(m, get_pass(split, end_block), ctx.blocks[split][1])
        in_csv = float(auc_table.at[ctx.run_id, f"{AUC_PREFIX}{split}"])
        if not auc == saved_cv[split] == in_csv:
            raise AssertionError(
                f"[{ctx.run_id} / {split}] AUC на valid-блоке {auc}: metrics.json {saved_cv[split]}, auc.csv {in_csv}"
            )
        self_check[split] = {"valid_block": ctx.blocks[split][1], "auc": auc, "auc_metrics_json": saved_cv[split],
                             "auc_csv": in_csv}

    rows = []
    for pair in pairs:
        m = models[pair["model"]]
        last_train, own_valid = ctx.blocks[pair["model"]]
        block = int(pair["block"])
        for mode in MODES:
            split, pass_end = mode_pass_spec(pair, mode, end_block)
            auc, n_rows, n_fraud = auc_on(m, get_pass(split, pass_end), block)
            rows.append({
                "experiment": ctx.name, "run_id": ctx.run_id, "model": pair["model"],
                "train_blocks": f"0-{last_train}", "valid_block": own_valid, "block": block,
                "blocks_after_train": block - last_train, "mode": mode, "pass_split": split,
                "pass_end_block": pass_end if pass_end is not None else ctx.blocks[split][1],
                "auc": auc, "n_rows": n_rows, "n_fraud": n_fraud,
            })
            print(f"[{ctx.name} / {pair['model']} / блок {block} / {mode}] AUC={auc:.5f} ({split})")

    for m in models.values():
        assert_untouched(m)
    info = {
        "run_id": ctx.run_id,
        "models": {s: {"path": str(m.path), "sha256": m.sha256, "tree_count": m.tree_count} for s, m in models.items()},
        "fold_blocks": {s: {"last_train_block": a, "valid_block": b} for s, (a, b) in ctx.blocks.items()},
        "self_check_own_valid_block": self_check,
        "passes_checked_against_saved": sorted(pass_seconds),
        "pass_seconds": pass_seconds,
        "predict_seconds": t_pred,
    }
    return pd.DataFrame(rows, columns=list(AUC_COLUMNS)), info


# ---------------------------------------------------------------------
# Метрики гипотез (06 §3.2)
# ---------------------------------------------------------------------


def reference_aucs(update_cfg: dict) -> pd.DataFrame:
    ref = update_cfg["reference"]
    table = pd.read_csv(ref["auc_csv"]).set_index("run_id")
    for key in ("bloom_run_id", "baseline_run_id"):
        if ref[key] not in table.index:
            raise ValueError(f"reference.{key} = {ref[key]!r} нет в {ref['auc_csv']}")
    return table


def hypotheses_table(auc: pd.DataFrame, update_cfg: dict) -> pd.DataFrame:
    """Строка на пару сравнения: AUC режимов bloom и exact, эталоны и разности H1–H4. Без порогов и вердиктов."""
    main = update_cfg["main_experiment"]
    (control,) = [e for e in update_cfg["experiments"] if e != main]
    ref, table = update_cfg["reference"], reference_aucs(update_cfg)
    wide = auc.pivot_table(index=["model", "block"], columns=["experiment", "mode"], values="auc")

    rows = []
    for pair in update_cfg["pairs"]:
        key = (pair["model"], int(pair["block"]))
        a = wide.loc[key]
        col = f"{AUC_PREFIX}{pair['retrain']}"
        retrain_main = float(table.at[ref["bloom_run_id"], col])
        retrain_base = float(table.at[ref["baseline_run_id"], col])
        d_main = a[(main, UPDATED)] - a[(main, FROZEN)]
        d_ctrl = a[(control, UPDATED)] - a[(control, FROZEN)]
        after = auc.loc[(auc["model"] == key[0]) & (auc["block"] == key[1]), "blocks_after_train"].iloc[0]
        rows.append({
            "model": key[0], "block": key[1], "blocks_after_train": int(after),
            f"auc_frozen_{main}": a[(main, FROZEN)], f"auc_updated_{main}": a[(main, UPDATED)],
            f"delta_update_{main}": d_main,
            f"auc_frozen_{control}": a[(control, FROZEN)], f"auc_updated_{control}": a[(control, UPDATED)],
            f"delta_update_{control}": d_ctrl,
            "delta_update_diff": d_main - d_ctrl,
            "retrain_fold": pair["retrain"],
            f"auc_retrain_{main}": retrain_main,
            f"retrain_minus_updated_{main}": retrain_main - a[(main, UPDATED)],
            "auc_retrain_baseline": retrain_base,
            f"updated_{main}_minus_retrain_baseline": a[(main, UPDATED)] - retrain_base,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------


def _git_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    return bool(out.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default=str(DEFAULT_CONFIG_PATH))
    args = parser.parse_args()
    t_start = time.perf_counter()
    config_path = Path(args.config)
    update_cfg = load_update_config(config_path)

    names = list(update_cfg["experiments"])
    configs = {n: experiment_config(update_cfg["experiments"][n]["run_id"]) for n in names}
    t0 = time.perf_counter()
    frames = load_frames(configs[names[0]][0])   # базовые блоки конфигов идентичны (правило 2)
    load_seconds = time.perf_counter() - t0

    tables, infos = [], {}
    for name in names:
        ctx = experiment_context(name, update_cfg, frames)
        table, info = evaluate_experiment(ctx, update_cfg)
        tables.append(table)
        infos[name] = {**info, "config_path": str(configs[name][1]), "config_git": _git_hash_object(configs[name][1])}
        del ctx

    auc = pd.concat(tables, ignore_index=True)
    hyp = hypotheses_table(auc, update_cfg)

    out_dir = Path(update_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    auc.to_csv(out_dir / AUC_OUT, index=False)
    hyp.to_csv(out_dir / HYPOTHESES_OUT, index=False)

    base_path = _base_config_path(configs[names[0]][1])
    meta = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "git_commit": _git_commit_hash(),
        "git_dirty": _git_dirty(),
        "config_path": str(config_path),
        "config_git": _git_hash_object(config_path),
        "base_config_git": _git_hash_object(base_path),
        "config": update_cfg,
        "end_block": end_block_of(update_cfg),
        "reference": update_cfg["reference"],
        "experiments": infos,
        "load_seconds": load_seconds,
        "total_seconds": time.perf_counter() - t_start,
        "peak_memory_bytes": _peak_memory_bytes(),
        "outputs": [str(out_dir / n) for n in (AUC_OUT, HYPOTHESES_OUT)],
    }
    (out_dir / META_OUT).write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"-> {out_dir / AUC_OUT}, {out_dir / HYPOTHESES_OUT}, {out_dir / META_OUT}")


if __name__ == "__main__":
    main()
