"""График эксперимента filter_update (бэклог update, задача U5; 06 §3.1, §3.2) — без проходов и моделей:

filter_update_auc_by_block.png — диаграмма «гантели» по парам сравнения pairs (порядок — как в конфиге).
Группа = пара (модель, блок, номер блока после обучающей части); в группе строки main_experiment (bloom@1%)
и контроля (exact — тоньше и бледнее). В строке — стрелка от AUC «заморожен» (полый маркер) к AUC
«обновляется» (закрашенный) с подписью Δ_update; в строке основного эксперимента — эталоны «переобучения»:
звезда — bloom@1%, ромб — baseline. Блоки разных пар ничем не соединяются.

Цвета — как в графиках 05 (src/bloom_figures.py): bloom — синий, exact — черный, baseline — серый.
Вход: out_dir/hypotheses.csv (U3). Параметры — configs/filter_update.yaml (figure.path, pairs, experiments,
main_experiment, reference)."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
import pandas as pd  # noqa: E402

from src import run_filter_update as fu  # noqa: E402
from src.bloom_figures import FOLD_COLORS, INK, INK_2, _AUC_AXIS, _save, _style, fmt_pct, fold_label, num  # noqa: E402
from src.config import load_experiment_config  # noqa: E402
from src.run_fpr_check import CONFIGS_DIR, experiment_of  # noqa: E402

STRUCTURE_COLORS = {"bloom": FOLD_COLORS[0], "exact": INK}
BASELINE_COLOR = INK_2
DELTA_FORMAT = "+.3f"

# Раскладка по вертикали (единицы оси Y, сверху вниз): заголовок группы, строка main, строка контроля.
GROUP_STEP = 3.2
MAIN_ROW_OFFSET, CONTROL_ROW_OFFSET = 1.0, 1.9
X_PAD_SHARE = 0.08          # запас оси X с каждой стороны — доля размаха всех точек
DELTA_OFFSET_PT = 6         # подпись Δ над строкой, в пунктах (больше полувысоты маркеров)
GROUP_LABEL_X = 0.005       # заголовок группы — от левого края осей (доля ширины)
FIGSIZE = (7.5, 5.6)

# Стиль строки: основной эксперимент и контроль.
ROW_STYLE = {
    "main": {"lw": 2.0, "alpha": 1.0, "ms": 9, "fontsize": 8.5},
    "control": {"lw": 1.0, "alpha": 0.45, "ms": 6.5, "fontsize": 7.5},
}
REF_MARKERS = {"bloom": ("*", 15), "baseline": ("D", 7)}
REF_ZORDER, POINT_ZORDER, ARROW_ZORDER = 5, 4, 3


def run_label(run_id: str) -> tuple[str, str | None]:
    """Подпись прогона и его структура (None — baseline): bloom@<ε>, exact, baseline."""
    extra = load_experiment_config(CONFIGS_DIR / f"{experiment_of(run_id)}.yaml")["extra_features"]
    structure = extra.get("structure")
    if structure == "bloom":
        return f"bloom@{fmt_pct(extra['fpr_f'])}", structure
    return (structure or "baseline"), structure


def group_label(model: str, block: int, after: int) -> str:
    return f"{fold_label(model)}, блок {block} ({after}-й после обучения)"


def delta_label(delta: float) -> str:
    return num(delta, DELTA_FORMAT)


def figure_data(hyp: pd.DataFrame, update_cfg: dict, labels: dict) -> list[dict]:
    """Группа на пару сравнения (порядок pairs): строки экспериментов (main, затем контроль) и эталоны.
    labels: имя эксперимента / run_id эталона → (подпись, структура)."""
    main = update_cfg["main_experiment"]
    names = [main] + [e for e in update_cfg["experiments"] if e != main]
    ref = update_cfg["reference"]
    groups = []
    for pair in update_cfg["pairs"]:
        model, block = pair["model"], int(pair["block"])
        sel = hyp[(hyp["model"] == model) & (hyp["block"] == block)]
        if len(sel) != 1:
            raise ValueError(f"hypotheses.csv: для пары {model} / блок {block} строк {len(sel)}, ожидается 1")
        r = sel.iloc[0]
        rows = []
        for name in names:
            label, structure = labels[name]
            rows.append({
                "name": name, "role": "main" if name == main else "control", "label": label,
                "structure": structure, "frozen": float(r[f"auc_frozen_{name}"]),
                "updated": float(r[f"auc_updated_{name}"]), "delta": float(r[f"delta_update_{name}"]),
            })
        after = int(r["blocks_after_train"])
        groups.append({
            "model": model, "block": block, "blocks_after_train": after,
            "label": group_label(model, block, after), "rows": rows,
            "refs": {
                "bloom": (labels[ref["bloom_run_id"]][0], float(r[f"auc_retrain_{main}"])),
                "baseline": (labels[ref["baseline_run_id"]][0], float(r["auc_retrain_baseline"])),
            },
        })
    return groups


def x_limits(groups: list[dict]) -> tuple[float, float]:
    xs = [v for g in groups for row in g["rows"] for v in (row["frozen"], row["updated"])]
    xs += [v for g in groups for _, v in g["refs"].values()]
    lo, hi = min(xs), max(xs)
    pad = X_PAD_SHARE * (hi - lo)
    return lo - pad, hi + pad


def plot_dumbbells(groups: list[dict], path: Path) -> tuple[Path, dict]:
    """Рисует и сохраняет график. Возвращает путь и объекты для проверок раскладки:
    points — Line2D маркеров (по одному на точку), deltas — подписи Δ, headers — заголовки групп."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _style(ax)
    ax.grid(False, axis="y")
    header_tf = blended_transform_factory(ax.transAxes, ax.transData)
    objs = {"points": [], "deltas": [], "headers": []}
    yticks, ylabels, ycolors = [], [], []

    for i, g in enumerate(groups):
        y0 = i * GROUP_STEP
        objs["headers"].append(ax.text(GROUP_LABEL_X, y0, g["label"], transform=header_tf, ha="left", va="center",
                                       fontsize=9, fontweight="bold", color=INK))
        for row in g["rows"]:
            st = ROW_STYLE[row["role"]]
            color = STRUCTURE_COLORS[row["structure"]]
            y = y0 + (MAIN_ROW_OFFSET if row["role"] == "main" else CONTROL_ROW_OFFSET)
            yticks.append(y)
            ylabels.append(row["label"])
            ycolors.append(color)
            shrink = st["ms"] / 2 + 1
            ax.annotate("", xy=(row["updated"], y), xytext=(row["frozen"], y), zorder=ARROW_ZORDER,
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": st["lw"], "alpha": st["alpha"],
                                    "shrinkA": shrink, "shrinkB": shrink, "mutation_scale": 8 + 2 * st["lw"]})
            objs["points"] += ax.plot(row["frozen"], y, marker="o", ms=st["ms"], mfc="white", mec=color,
                                      mew=st["lw"], alpha=st["alpha"], linestyle="none", zorder=POINT_ZORDER)
            objs["points"] += ax.plot(row["updated"], y, marker="o", ms=st["ms"], mfc=color, mec=color,
                                      alpha=st["alpha"], linestyle="none", zorder=POINT_ZORDER)
            objs["deltas"].append(ax.annotate(
                delta_label(row["delta"]), xy=((row["frozen"] + row["updated"]) / 2, y),
                xytext=(0, DELTA_OFFSET_PT), textcoords="offset points", ha="center", va="bottom",
                fontsize=st["fontsize"], color=color, alpha=max(st["alpha"], 0.7)))
            if row["role"] == "main":
                for key, color_ref in (("bloom", STRUCTURE_COLORS["bloom"]), ("baseline", BASELINE_COLOR)):
                    marker, ms = REF_MARKERS[key]
                    objs["points"] += ax.plot(g["refs"][key][1], y, marker=marker, ms=ms, mfc=color_ref,
                                              mec="white", mew=1, linestyle="none", zorder=REF_ZORDER)

    ax.set_xlim(*x_limits(groups))
    ax.set_ylim(len(groups) * GROUP_STEP - GROUP_STEP + CONTROL_ROW_OFFSET + 0.6, -0.6)
    ax.set_yticks(yticks, ylabels)
    for tick, color in zip(ax.get_yticklabels(), ycolors):
        tick.set_color(color)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(_AUC_AXIS)
    ax.set_xlabel("AUC", color=INK)
    ax.set_title("AUC модели без переобучения: F заморожен → F обновляется", color=INK, fontsize=11, loc="left")

    bloom_ref, base_ref = groups[0]["refs"]["bloom"][0], groups[0]["refs"]["baseline"][0]
    handles = [
        Line2D([], [], marker="o", ms=8, mfc="white", mec=INK, mew=1.5, linestyle="none", label="заморожен"),
        Line2D([], [], marker="o", ms=8, mfc=INK, mec=INK, linestyle="none", label="обновляется"),
        Line2D([], [], marker=REF_MARKERS["bloom"][0], ms=REF_MARKERS["bloom"][1], mfc=STRUCTURE_COLORS["bloom"],
               mec="white", linestyle="none", label=f"переобучение {bloom_ref}"),
        Line2D([], [], marker=REF_MARKERS["baseline"][0], ms=REF_MARKERS["baseline"][1], mfc=BASELINE_COLOR,
               mec="white", linestyle="none", label=f"переобучение {base_ref}"),
    ]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    return _save(fig, path), {"fig": fig, "ax": ax, **objs}


def make_figure(update_cfg: dict) -> Path:
    hyp = pd.read_csv(Path(update_cfg["out_dir"]) / fu.HYPOTHESES_OUT)
    r = update_cfg["reference"]
    labels = {**{name: run_label(exp["run_id"]) for name, exp in update_cfg["experiments"].items()},
              **{r[k]: run_label(r[k]) for k in ("bloom_run_id", "baseline_run_id")}}
    path = Path(update_cfg["figure"]["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out, _ = plot_dumbbells(figure_data(hyp, update_cfg, labels), path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", nargs="?", default=str(fu.DEFAULT_CONFIG_PATH))
    args = parser.parse_args()
    print(f"График: {make_figure(fu.load_update_config(args.config))}")


if __name__ == "__main__":
    main()
