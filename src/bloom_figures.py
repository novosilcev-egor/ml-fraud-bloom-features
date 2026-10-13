"""Графики сводки bloom / exact (бэклог bloom, задача 8) по таблицам src/run_bloom_grid.py — без проходов:

* (а) delta_auc_vs_fpr.png — ΔAUC к exact на фолде от фактического построчного FPR фильтра F признака
  на eval; точка = фолд × ε, подпись — номинальный ε; полоса шума ±|ΔAUC| одной точки сетки;
* (б) lift_<признак>_forecast.png — lift признака: прогноз 04 §3.4 на фактическом FPR против замера;
* (в) cv_auc_vs_eps.png — CV-mean AUC bloom от номинального ε с уровнями baseline и exact (CV-mean);
  фолды против своих уровней — на графике (а);
* (г) memory_vs_eps.png — суммарная память фильтров от ε с уровнями exact (факт и минимум 8 байт / элемент).

Вход: reports/bloom_grid/auc.csv, reports/bloom_features.csv, reports/bloom_memory.csv. Выход: reports/figures/."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_experiment_config  # noqa: E402
from src.run_fpr_check import CONFIGS_DIR, experiment_of  # noqa: E402

FIG_SUBDIR = "figures"
GRID_SUBDIR = "bloom_grid"
CV_PREFIX = "cv_fold_"
DEFAULT_MEMORY_SPLIT = "submit"
DPI = 200
KIB, MIB = 2**10, 2**20
LOG_TICKS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
DECADE_TICKS = (1, 10, 100, 1_000, 10_000, 100_000)
AUC_TICK_STEP = 0.005   # (в): шаг делений оси AUC
LABELED_FOLD = "cv_fold_1"   # (б): подписи ε только у одного фолда — точки фолдов у диагонали накладываются

# Палитра: категориальные слоты 1–3 (фолды), чернила текста и опорных линий.
FOLD_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
FOLD_MARKERS = ("o", "s", "^")
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e5e4e0"


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def num(x: float, spec: str = "g") -> str:
    """Число по-русски независимо от локали: запятая — десятичный разделитель, узкий пробел — тысячи."""
    return format(x, spec).replace(",", "\u202f").replace(".", ",").replace("-", "−")


def fmt_pct(share: float) -> str:
    return f"{num(round(share * 100, 10))}%"


fmt_eps = fmt_pct

# Округление гасит хвосты float у значений делений (0.30000000000000004).
_NUM_AXIS = FuncFormatter(lambda x, _: num(round(x, 10)))
_AUC_AXIS = FuncFormatter(lambda x, _: num(x, ".3f"))
_PCT_AXIS = FuncFormatter(lambda x, _: fmt_pct(x))
_INT_AXIS = FuncFormatter(lambda x, _: num(x, ",.0f"))


def _plain_log_axis(axis, lo: float, hi: float, ticks: tuple[int, ...] = LOG_TICKS) -> None:
    """Лог-ось с обычными метками (2, 5, 10, 20, 50 …) из ticks в пределах [lo, hi]."""
    axis.set_ticks([t for t in ticks if lo <= t <= hi])
    axis.set_major_formatter(_INT_AXIS)
    axis.set_minor_formatter(NullFormatter())


def fold_label(split: str) -> str:
    return split.replace(CV_PREFIX, "fold ")


def _folds(auc: pd.DataFrame) -> list[str]:
    return sorted(c.removeprefix("auc_") for c in auc.columns if c.startswith(f"auc_{CV_PREFIX}"))


def _roles(auc: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """baseline (ε не определен), exact (ε = 0, ΔAUC к себе = 0) и точки сетки (ε > 0)."""
    base = auc[auc["eps"].isna()]
    ref = auc[(auc["eps"] == 0) & (auc["d_exact_mean"] == 0)]
    if len(base) != 1 or len(ref) != 1:
        raise ValueError(f"auc.csv: ожидалась одна строка baseline и одна exact, получено {len(base)} и {len(ref)}")
    return base.iloc[0], ref.iloc[0], auc[auc["eps"] > 0].sort_values("eps")


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _noise(grid: pd.DataFrame, noise_eps: float, noise_split: str) -> float:
    """Уровень шума: |ΔAUC к exact| одной точки сетки (ε, фолд)."""
    noise_row = grid[grid["eps"] == noise_eps]
    if len(noise_row) != 1:
        raise ValueError(f"нет точки сетки ε = {noise_eps} для оценки шума")
    return abs(noise_row[f"d_exact_{noise_split}"].iat[0])


def plot_delta_auc_vs_fpr(auc, features, feature, noise_eps, noise_split, path) -> Path:
    _, _, grid = _roles(auc)
    noise = _noise(grid, noise_eps, noise_split)
    fpr = features[(features["feature"] == feature) & (features["eps"] > 0)]
    (filter_name,) = fpr["filters"].unique()

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    _style(ax)
    ax.axhspan(-noise, noise, color=INK_2, alpha=0.12, linewidth=0,
               label=f"шум ±{num(noise, '.4f')}: |ΔAUC| при ε = {fmt_eps(noise_eps)}, {fold_label(noise_split)} (одна точка)")
    ax.axhline(0, color=INK_2, linewidth=1)
    for i, split in enumerate(_folds(auc)):
        pts = fpr[fpr["split"] == split].merge(grid[["eps", f"d_exact_{split}"]], on="eps")
        ax.scatter(pts["fpr_row_eval"], pts[f"d_exact_{split}"], s=40, color=FOLD_COLORS[i],
                   marker=FOLD_MARKERS[i], edgecolor="white", linewidth=1, label=fold_label(split), zorder=3)
        for _, p in pts.iterrows():
            ax.annotate(fmt_eps(p["eps"]), (p["fpr_row_eval"], p[f"d_exact_{split}"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=7, color=INK_2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(_PCT_AXIS)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(_NUM_AXIS)
    ax.set_xlabel(f"фактический построчный FPR {filter_name} на eval фолда", color=INK)
    ax.set_ylabel("ΔAUC к exact на фолде", color=INK)
    ax.set_title(f"ΔAUC к exact от фактического FPR фильтра {filter_name} (признак {feature})", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    return _save(fig, path)


def plot_lift_forecast(features, feature, path) -> Path:
    t = features[(features["feature"] == feature) & (features["eps"] > 0)]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    _style(ax)
    lo = min(t["lift"].min(), t["lift_forecast_actual"].min()) * 0.8
    hi = max(t["lift"].max(), t["lift_forecast_actual"].max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--", label="прогноз = замер")
    for i, split in enumerate(sorted(t["split"].unique())):
        pts = t[t["split"] == split]
        labeled = split == LABELED_FOLD
        ax.scatter(pts["lift_forecast_actual"], pts["lift"], s=40, color=FOLD_COLORS[i], marker=FOLD_MARKERS[i],
                   edgecolor="white", linewidth=1, zorder=3,
                   label=f"{fold_label(split)} (подписи — номинальный ε)" if labeled else fold_label(split))
        for _, p in pts[pts["split"] == LABELED_FOLD].iterrows():
            ax.annotate(fmt_eps(p["eps"]), (p["lift_forecast_actual"], p["lift"]), xytext=(-7, 5),
                        textcoords="offset points", fontsize=7, color=INK_2, ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    _plain_log_axis(ax.xaxis, lo, hi)
    _plain_log_axis(ax.yaxis, lo, hi)
    ax.set_xlabel("прогноз 04 §3.4 на фактическом FPR (p, L — exact того же фолда)", color=INK)
    ax.set_ylabel("замеренный lift на eval", color=INK)
    ax.set_title(f"lift {feature}: прогноз против замера", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    return _save(fig, path)


def plot_cv_auc_vs_eps(auc, noise_eps, noise_split, path) -> Path:
    base, ref, grid = _roles(auc)
    noise = _noise(grid, noise_eps, noise_split)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _style(ax)
    ax.axhspan(ref["auc_mean"] - noise, ref["auc_mean"] + noise, color=INK_2, alpha=0.12, linewidth=0,
               label=f"шум ±{num(noise, '.4f')} (оценка на уровне фолда)")
    ax.axhline(ref["auc_mean"], color=INK, linewidth=1.5, label=f"exact, CV-mean: {num(ref['auc_mean'], '.4f')}")
    ax.axhline(base["auc_mean"], color=INK_2, linewidth=1.5, linestyle="--",
               label=f"baseline, CV-mean: {num(base['auc_mean'], '.4f')}")
    ax.plot(grid["eps"], grid["auc_mean"], color=FOLD_COLORS[0], linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", label="bloom, CV-mean", zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(grid["eps"], [fmt_eps(e) for e in grid["eps"]])
    ax.minorticks_off()
    ax.set_xlabel("номинальный ε", color=INK)
    ax.yaxis.set_major_locator(MultipleLocator(AUC_TICK_STEP))
    low = min(base["auc_mean"], grid["auc_mean"].min())
    ax.set_ylim(bottom=math.floor(low / AUC_TICK_STEP) * AUC_TICK_STEP)
    ax.yaxis.set_major_formatter(_AUC_AXIS)
    ax.set_ylabel("AUC", color=INK)
    ax.set_title("AUC CV от ε", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    return _save(fig, path)


def plot_memory_vs_eps(memory, memory_split, path) -> Path:
    bloom = memory[memory["structure"] == "bloom"].groupby("eps")["bytes_total"].first().sort_index()
    exact = memory[(memory["structure"] == "exact") & (memory["split"] == memory_split)]
    if len(exact) != 1:
        raise ValueError(f"bloom_memory.csv: нет единственной строки exact на сплите {memory_split!r}")
    exact = exact.iloc[0]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    _style(ax)
    ax.axhline(exact["bytes_total"] / KIB, color=INK, linewidth=1.5,
               label=f"exact, хеш-таблица: {num(exact['bytes_total'] / MIB, '.2f')} МиБ")
    ax.axhline(exact["bytes_min_total"] / KIB, color=INK_2, linewidth=1.5, linestyle="--",
               label=f"exact, минимум 8 байт / элемент ({memory_split}): {num(exact['bytes_min_total'] / MIB, '.2f')} МиБ")
    ax.plot(bloom.index, bloom.values / KIB, color=FOLD_COLORS[0], linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", label="bloom, 11 фильтров (×N — во сколько раз меньше хеш-таблицы exact)",
            zorder=3)
    for eps, b in bloom.items():
        ratio = exact["bytes_total"] / b
        ax.annotate(f"{num(b / KIB, ',.0f')} КиБ\n×{num(ratio, '.0f' if ratio >= 10 else '.1f')}", (eps, b / KIB),
                    xytext=(0, 8), textcoords="offset points", fontsize=7, color=INK_2, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    lo, hi = bloom.min() / KIB / 2, exact["bytes_total"] / KIB * 2
    ax.set_ylim(lo, hi)
    _plain_log_axis(ax.yaxis, lo, hi, DECADE_TICKS)
    ax.set_xticks(bloom.index, [fmt_eps(e) for e in bloom.index])
    ax.minorticks_off()
    ax.set_xlabel("номинальный ε", color=INK)
    ax.set_ylabel("суммарный размер структур, КиБ", color=INK)
    ax.set_title("Память 11 структур от ε", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    return _save(fig, path)


def make_figures(reports_dir: Path, feature: str, noise_eps: float, noise_split: str, memory_split: str) -> list[Path]:
    auc = pd.read_csv(reports_dir / GRID_SUBDIR / "auc.csv")
    features = pd.read_csv(reports_dir / "bloom_features.csv")
    memory = pd.read_csv(reports_dir / "bloom_memory.csv")
    out = reports_dir / FIG_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    return [
        plot_delta_auc_vs_fpr(auc, features, feature, noise_eps, noise_split, out / "delta_auc_vs_fpr.png"),
        plot_lift_forecast(features, feature, out / f"lift_{feature}_forecast.png"),
        plot_cv_auc_vs_eps(auc, noise_eps, noise_split, out / "cv_auc_vs_eps.png"),
        plot_memory_vs_eps(memory, memory_split, out / "memory_vs_eps.png"),
    ]


def main() -> None:
    from src.run_bloom_grid import DEFAULT_LIFT_FEATURE, DEFAULT_NOISE_EPS, DEFAULT_NOISE_SPLIT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact", required=True, help="run_id exact (конфиг → reports_dir)")
    parser.add_argument("--lift-feature", default=DEFAULT_LIFT_FEATURE)
    parser.add_argument("--noise-eps", type=float, default=DEFAULT_NOISE_EPS)
    parser.add_argument("--noise-split", default=DEFAULT_NOISE_SPLIT)
    parser.add_argument("--memory-split", default=DEFAULT_MEMORY_SPLIT)
    args = parser.parse_args()
    config = load_experiment_config(CONFIGS_DIR / f"{experiment_of(args.exact)}.yaml")
    for path in make_figures(Path(config["paths"]["reports_dir"]), args.lift_feature, args.noise_eps,
                             args.noise_split, args.memory_split):
        print(f"График: {path}")


if __name__ == "__main__":
    main()
