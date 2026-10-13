"""Бенчмарк скорости и памяти структур (04_entities_eda, §9.1, §9.5; бэклог bloom, задача 9). Вне пайплайна.

Замеряются ядра src/structures.py — те же njit-функции, что в пайплайне: фильтр Блума и точная
структура (хеш-таблица h1 с открытой адресацией). Хеширование mmh3 одинаково для обеих структур
и в замер ядер не входит — его стоимость отдельной справочной строкой (ключей в секунду).

* сетка (section = grid): n × ε, синтетика — настоящие хеши src/hashing.py от строк; операции
  insert (n ключей в пустую структуру), query_hit (те же ключи), query_miss (n отсутствующих ключей —
  у фильтра ранний выход по первому нулевому биту); exact от ε не зависит — один раз на n;
* реальная n (real_n): те же операции на синтетике при n — емкости реального фильтра;
* реальный проход (real_pass): query-then-update по потоку реального фильтра на сплите, как
  в run_filter_pass; exact — _exact_pass из filter_pass, bloom — _bloom_only_pass (зеркальная копия
  _exact_pass без теневой точной структуры, иначе время bloom включало бы exact); единица — строка потока;
* hashing: hash_keys на синтетических строках.

Методика: прогрев JIT до замеров, один поток, сборщик мусора отключен на время замера. Замер — пакеты
операций подряд, пока их суммарное время не достигнет min_time_ms; нс / операцию = общее время / общее
число операций. Перед каждым пакетом вставок (и прохода) структура обнуляется на месте вне замера —
состояние как у новой; ключи синтетики в каждом пакете переставляются вне замера (seed из base.yaml). В отчет — медиана, min и max по repeats замерам.
Память: байты фильтра (m/8), фактические байты таблицы exact и минимум 8 байт / элемент.

Параметры — configs/benchmark.yaml. Выход: reports/bloom_benchmark.csv, reports/figures/bloom_benchmark.png."""

import argparse
import gc
import importlib.metadata
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402

from src.bloom_figures import (  # noqa: E402
    FIG_SUBDIR, INK, INK_2, _INT_AXIS, _plain_log_axis, _save, _style, fmt_eps, num,
)
from src.capacity import UNLABELED_FAMILIES, filter_capacities  # noqa: E402
from src.config import load_config, load_experiment_config  # noqa: E402
from src.data import load_split, sort_by_transaction_dt  # noqa: E402
from src.features import build_candidate_features  # noqa: E402
from src.filter_pass import _exact_pass, _release_positions, stream_hashes  # noqa: E402
from src.hashing import filter_seed, hash_keys, load_or_build_hashes  # noqa: E402
from src.pipeline import _git_commit_hash  # noqa: E402
from src.structures import (  # noqa: E402
    BloomFilter, ExactSet, _bloom_insert_many, _bloom_query_many, _exact_insert_many, _exact_query_many,
    bloom_insert, bloom_params, bloom_query, exact_slots,
)

DEFAULT_CONFIG = "configs/benchmark.yaml"
SUPPORTED_REAL_SPLIT = "submit"
NS_PER_US = 1_000                  # нс / операцию → млн операций / с: 1000 / нс
NS_PER_MS = 1_000_000
BITS_PER_BYTE = 8
EXACT_ELEMENT_BYTES = np.dtype(np.uint64).itemsize   # минимум exact: 8 байт на элемент

GRID_OPS = ("insert", "query_hit", "query_miss")
OP_TITLES = {"insert": "вставка", "query_hit": "запрос «есть»", "query_miss": "запрос «нет»"}
# Ординальная шкала синего (bloom): темнее — меньше ε; маркер — вторичное кодирование.
BLOOM_SHADES = ("#104281", "#2a78d6", "#86b6ef")
BLOOM_MARKERS = ("o", "s", "^")
EXACT_MARKER = "D"

COLUMNS = (
    "section", "structure", "operation", "filter", "n", "eps", "m", "k", "slots", "load_factor",
    "n_ops", "n_queries", "n_inserts", "repeats", "batches_min", "ns_per_op_median", "ns_per_op_min", "ns_per_op_max",
    "mops_median", "yes_share", "bytes", "bytes_min", "bits_per_element",
)
ENV_COLUMNS = ("cpu", "os", "python", "numba", "numpy", "mmh3", "git_commit", "date")


# ---------------------------------------------------------------------
# Ядро прохода bloom без теневой точной структуры
# ---------------------------------------------------------------------


@njit(cache=True)
def _bloom_only_pass(bits, m, k, stats, h1, h2, query_mask, insert_rows, release, answers):
    """Зеркальная копия filter_pass._exact_pass: тот же цикл, очередь release и порядок
    query-then-update; отличаются только вызовы структуры."""
    ptr = 0
    for i in range(h1.shape[0]):
        while ptr < insert_rows.shape[0] and release[ptr] <= i:
            j = insert_rows[ptr]
            bloom_insert(bits, m, k, h1[j], h2[j], stats)
            ptr += 1
        if query_mask[i]:
            answers[i] = bloom_query(bits, m, k, h1[i], h2[i])
    while ptr < insert_rows.shape[0]:
        j = insert_rows[ptr]
        bloom_insert(bits, m, k, h1[j], h2[j], stats)
        ptr += 1


# ---------------------------------------------------------------------
# Замер
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class Method:
    repeats: int                 # замеров на точку
    min_time_ns: int             # нижняя граница суммарного времени одного замера
    rng: np.random.Generator     # перестановки ключей между пакетами


def _permuted(rng: np.random.Generator, h1: np.ndarray, h2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ключи пакета в новом порядке (вне замера). Повтор одного и того же пакета дает предсказателю
    ветвлений CPU выучить исходы — при малых n замер занижался в 2–4 раза. Набор ключей тот же."""
    order = rng.permutation(h1.shape[0])
    return h1[order], h2[order]


def _time(run, prepare, method: Method) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Замер = пакеты run(*prepare()) подряд, пока суммарное время пакетов не достигнет min_time_ns;
    prepare() (сброс структуры) — вне замера. Возвращает нс на пакет по замерам (сумма / число пакетов),
    число пакетов по замерам и (аргументы, результат) последнего пакета — для yes_share и заполненной структуры."""
    samples = np.empty(method.repeats, dtype=np.float64)
    batches = np.empty(method.repeats, dtype=np.int64)
    for r in range(method.repeats):
        total, count = 0, 0
        while count == 0 or total < method.min_time_ns:
            args = prepare()
            gc.disable()
            try:
                t0 = time.perf_counter_ns()
                out = run(*args)
                total += time.perf_counter_ns() - t0
            finally:
                gc.enable()
            count += 1
        samples[r], batches[r] = total / count, count
    return samples, batches, (args, out)


def _timing(samples: np.ndarray, batches: np.ndarray, n_ops: int) -> dict:
    """n_ops — операций в одном пакете; нс / операцию = время замера / (пакетов × n_ops)."""
    per_op = samples / n_ops
    median = float(np.median(per_op))
    return {
        "n_ops": n_ops,
        "repeats": len(samples),
        "batches_min": int(batches.min()),
        "ns_per_op_median": median,
        "ns_per_op_min": float(per_op.min()),
        "ns_per_op_max": float(per_op.max()),
        "mops_median": NS_PER_US / median,
    }


def _bloom_memory(n: int, eps: float) -> dict:
    m, k = bloom_params(n, eps)
    nbytes = m // BITS_PER_BYTE
    return {"m": m, "k": k, "bytes": nbytes, "bits_per_element": nbytes * BITS_PER_BYTE / n}


def _exact_memory(n: int, load_factor: float) -> dict:
    slots = exact_slots(n, load_factor)
    nbytes = slots * EXACT_ELEMENT_BYTES
    return {
        "slots": slots, "load_factor": load_factor, "bytes": nbytes,
        "bytes_min": n * EXACT_ELEMENT_BYTES, "bits_per_element": nbytes * BITS_PER_BYTE / n,
    }


# ---------------------------------------------------------------------
# Синтетика
# ---------------------------------------------------------------------


def _synthetic_keys(template: str, start: int, stop: int) -> pd.Series:
    return pd.Series([template.format(i=i) for i in range(start, stop)])


def synthetic_hashes(template: str, count: int, seed: int, undefined: str, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """h1, h2 строк template.format(i) для i < count — hash_keys частями по chunk."""
    h1, h2 = np.empty(count, dtype=np.uint64), np.empty(count, dtype=np.uint64)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        a, b, defined = hash_keys(_synthetic_keys(template, start, stop), seed, undefined)
        if not defined.all():
            raise ValueError(f"синтетический ключ совпал с маркером неопределенного {undefined!r}")
        h1[start:stop], h2[start:stop] = a, b
    return h1, h2


def bench_point(section: str, n: int, hit: tuple, miss: tuple, fprs: list[float], load_factor: float,
                method: Method, filter_label: str) -> list[dict]:
    """insert / query_hit / query_miss для exact и bloom при каждом ε на первых n ключах hit и miss."""
    h1, h2 = hit[0][:n], hit[1][:n]
    q1, q2 = miss[0][:n], miss[1][:n]
    rows = []
    base = {"section": section, "filter": filter_label, "n": n}

    def ops(structure, memory, insert, query, fresh, state):
        samples, batches, (args, _) = _time(insert, fresh, method)
        filled = state(args)
        rows.append({**base, **structure, **memory, "operation": "insert", **_timing(samples, batches, n)})
        for op, (a, b) in (("query_hit", (h1, h2)), ("query_miss", (q1, q2))):
            samples, batches, (_, out) = _time(query, lambda: (*filled, *_permuted(method.rng, a, b)), method)
            rows.append({**base, **structure, **memory, "operation": op, **_timing(samples, batches, n),
                         "yes_share": float(out.mean())})

    # exact: аргументы ядер — (slots, h1, h2, stats)
    exact = ExactSet(n, load_factor)
    ops(
        {"structure": "exact"}, _exact_memory(n, load_factor),
        insert=lambda slots, stats, a, b: _exact_insert_many(slots, a, b, stats),
        query=lambda slots, stats, a, b: _exact_query_many(slots, a, b, stats),
        fresh=lambda: (*_reset_exact(exact), *_permuted(method.rng, h1, h2)),
        state=lambda args: args[:2],
    )
    for eps in fprs:
        bloom = BloomFilter(n, eps)
        ops(
            {"structure": "bloom", "eps": eps}, _bloom_memory(n, eps),
            insert=lambda bits, m, k, stats, a, b: _bloom_insert_many(bits, m, k, a, b, stats),
            query=lambda bits, m, k, stats, a, b: _bloom_query_many(bits, m, k, a, b),
            fresh=lambda bloom=bloom: (*_reset_bloom(bloom), *_permuted(method.rng, h1, h2)),
            state=lambda args: args[:4],
        )
    return rows


# Свежая структура для пакета вставок — обнулением массивов одной структуры на месте, вне замера.
# Не новым выделением: np.zeros отдает страницы памяти лениво, и первое касание (page fault) попало бы
# в замер; после fill(0) страницы уже резидентны. Состояние после сброса — как у новой структуры.


def _reset_exact(s: ExactSet) -> tuple:
    s.slots.fill(0)
    s.stats.fill(0)
    return s.slots, s.stats


def _reset_bloom(b: BloomFilter) -> tuple:
    b.bits.fill(0)
    b.stats.fill(0)
    return b.bits, b.m, b.k, b.stats


# ---------------------------------------------------------------------
# Реальный поток
# ---------------------------------------------------------------------


def real_filter_stream(exp_config: dict, family: str, key: str) -> tuple[tuple, int]:
    """(h1, h2, defined) фильтра по потоку train → test и его емкость — как в пайплайне."""
    if family not in UNLABELED_FAMILIES:
        raise ValueError(f"реальная точка: поддерживаются фильтры семейств {sorted(UNLABELED_FAMILIES)} "
                         f"(без меток и задержки), получено {family!r}")
    frames, hashes = {}, {}
    for part in ("train", "test"):
        print(f"Загружаю {part}...")
        frames[part] = build_candidate_features(sort_by_transaction_dt(load_split(exp_config, part)), exp_config)
        hashes[part] = load_or_build_hashes(frames[part], exp_config, part)
    y_train = frames["train"][exp_config["features"]["target"]].to_numpy(dtype=np.float64)
    capacities = filter_capacities(hashes["train"], hashes["test"], y_train, exp_config)
    stream = stream_hashes(hashes["train"], hashes["test"])
    h1, h2, defined = (np.ascontiguousarray(a) for a in stream.filters[(family, key)])
    return (h1, h2, defined), capacities[(family, key)]


def bench_real_pass(stream: tuple, n: int, fprs: list[float], load_factor: float, method: Method,
                    filter_label: str) -> list[dict]:
    """Проход сабмита для фильтра S: запрос и вставка на каждой строке с определенным ключом,
    без задержки (release = i + 1), конец прохода — весь поток (eval — весь test).
    Порядок строк не переставляется — это порядок потока (query-then-update)."""
    h1, h2, defined = stream
    insert_rows, release = _release_positions(defined, np.empty(0, dtype=np.int64), len(defined), delayed=False)
    n_rows = len(h1)
    base = {"section": "real_pass", "filter": filter_label, "n": n, "operation": "pass",
            "n_queries": int(defined.sum()), "n_inserts": len(insert_rows)}

    ans = np.zeros(n_rows, dtype=bool)

    def answers():
        ans.fill(False)
        return ans

    rows = []
    exact = ExactSet(n, load_factor)
    samples, batches, (args, _) = _time(
        _exact_pass,
        lambda: (*_reset_exact(exact), h1, h2, defined, insert_rows, release, answers()),
        method,
    )
    rows.append({**base, "structure": "exact", **_exact_memory(n, load_factor),
                 **_timing(samples, batches, n_rows), "yes_share": float(args[-1][defined].mean())})
    for eps in fprs:
        bloom = BloomFilter(n, eps)
        samples, batches, (args, _) = _time(
            _bloom_only_pass,
            lambda bloom=bloom: (*_reset_bloom(bloom), h1, h2, defined, insert_rows, release, answers()),
            method,
        )
        rows.append({**base, "structure": "bloom", "eps": eps, **_bloom_memory(n, eps),
                     **_timing(samples, batches, n_rows), "yes_share": float(args[-1][defined].mean())})
    return rows


# ---------------------------------------------------------------------
# Хеширование (справочно)
# ---------------------------------------------------------------------


def bench_hashing(template: str, count: int, seed: int, undefined: str, method: Method) -> dict:
    keys = _synthetic_keys(template, 0, count)
    samples, batches, _ = _time(hash_keys, lambda: (keys, seed, undefined), method)
    return {"section": "hashing", "structure": "mmh3", "operation": "hash", "n": count,
            **_timing(samples, batches, count)}


# ---------------------------------------------------------------------
# Окружение
# ---------------------------------------------------------------------


def _cpu() -> str:
    system = platform.system()
    if system == "Darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    if system == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def environment() -> dict:
    return {
        "cpu": _cpu(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numba": importlib.metadata.version("numba"),
        "numpy": np.__version__,
        "mmh3": importlib.metadata.version("mmh3"),
        "git_commit": _git_commit_hash(),
        "date": datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------
# График
# ---------------------------------------------------------------------


def _eps_label(eps: float) -> str:
    return f"bloom, ε = {fmt_eps(eps)}"


def plot_benchmark(df: pd.DataFrame, fprs: list[float], path: Path) -> Path:
    synth = df[df["section"].isin(["grid", "real_n"])]
    real = df[df["section"] == "real_pass"]
    real_n = int(real["n"].iat[0]) if len(real) else None
    real_label = real["filter"].iat[0] if len(real) else None
    n_ticks = sorted(df.loc[df["section"] == "grid", "n"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    curves = [("exact", None, INK, EXACT_MARKER, "exact (хеш-таблица)")]
    curves += [("bloom", eps, BLOOM_SHADES[i], BLOOM_MARKERS[i], _eps_label(eps)) for i, eps in enumerate(fprs)]

    ns = synth[["ns_per_op_min", "ns_per_op_max"]]
    lo, hi = ns.min().min() / 1.5, ns.max().max() * 1.5
    for ax, op in zip(axes.flat, GRID_OPS):
        _style(ax)
        for structure, eps, color, marker, label in curves:
            t = synth[(synth["operation"] == op) & (synth["structure"] == structure)]
            if eps is not None:
                t = t[t["eps"] == eps]
            t = t.sort_values("n")
            y = t["ns_per_op_median"]
            ax.errorbar(t["n"], y, yerr=[y - t["ns_per_op_min"], t["ns_per_op_max"] - y], color=color,
                        marker=marker, markersize=8, markeredgecolor="white", linewidth=2, capsize=3, label=label,
                        zorder=3)
        if real_n is not None:
            ax.axvline(real_n, color=INK_2, linewidth=1, linestyle="--")
            ax.annotate(f"{real_label}\nn = {num(real_n, ',.0f')}", (real_n, hi), xytext=(4, -4),
                        textcoords="offset points", fontsize=7, color=INK_2, va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(n_ticks)
        ax.xaxis.set_major_formatter(_INT_AXIS)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(lo, hi)
        _plain_log_axis(ax.yaxis, lo, hi)
        ax.set_xlabel("n — вставленных различных ключей", color=INK)
        ax.set_ylabel("нс / операцию (медиана, усы — min / max)", color=INK)
        ax.set_title(OP_TITLES[op], color=INK, fontsize=11, loc="left")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.02))

    ax = axes.flat[3]
    _style(ax)
    if len(real):
        order = [("exact", None, INK, "exact")] + [("bloom", eps, BLOOM_SHADES[i], f"bloom, {fmt_eps(eps)}")
                                                  for i, eps in enumerate(fprs)]
        labels, values, colors, mops = [], [], [], []
        for structure, eps, color, label in order:
            r = real[real["structure"] == structure]
            if eps is not None:
                r = r[r["eps"] == eps]
            labels.append(label)
            values.append(r["ns_per_op_median"].iat[0])
            mops.append(r["mops_median"].iat[0])
            colors.append(color)
        y = np.arange(len(labels))
        ax.barh(y, values, color=colors, height=0.6, edgecolor="white", linewidth=2)
        for yi, v, mp in zip(y, values, mops):
            ax.annotate(f"{num(v, '.1f')} нс · {num(mp, '.0f')} млн строк/с", (v, yi), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=INK_2, va="center")
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.6)
        ax.xaxis.set_major_formatter(_INT_AXIS)
        ax.grid(False, axis="y")
        n_rows = int(real["n_ops"].iat[0])
        ax.set_xlabel("нс / строку потока (медиана)", color=INK)
        ax.set_title(f"проход query-then-update, {real_label}: {num(n_rows, ',.0f')} строк", color=INK,
                     fontsize=11, loc="left")
    fig.suptitle("Скорость ядер фильтра Блума и точной структуры (numba, один поток)", color=INK, fontsize=12,
                 x=0.01, ha="left")
    return _save(fig, path)


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------


def run_benchmark(bench: dict, exp_config: dict) -> pd.DataFrame:
    extra = exp_config["extra_features"]
    load_factor = extra["exact_structure"]["load_factor"]
    undefined = extra["key_undefined"]
    fprs = list(bench["fpr_grid"])
    rng = np.random.default_rng(exp_config["seed"])
    method = Method(repeats=bench["repeats"], min_time_ns=bench["min_time_ms"] * NS_PER_MS, rng=rng)
    syn, real = bench["synthetic"], bench["real"]
    if real["split"] != SUPPORTED_REAL_SPLIT:
        raise ValueError(f"real.split = {real['split']!r}: поддерживается только {SUPPORTED_REAL_SPLIT!r}")
    syn_label = "{}:{}".format(*syn["filter"])
    real_label = "{}:{}".format(*real["filter"])
    seed = filter_seed(*syn["filter"], exp_config)

    stream, n_real = real_filter_stream(exp_config, *real["filter"])
    print(f"Реальная точка {real_label}: n = {n_real}, строк потока = {len(stream[0])}")

    n_max = max([*bench["n_grid"], n_real])
    print(f"Хеширую синтетику: {n_max} + {n_max} ключей...")
    hit = synthetic_hashes(syn["hit_template"], n_max, seed, undefined, syn["chunk"])
    miss = synthetic_hashes(syn["miss_template"], n_max, seed, undefined, syn["chunk"])

    # Прогрев JIT: все ядра на тех же dtype, результаты отбрасываются.
    warm = bench["warmup_n"]
    once = Method(repeats=1, min_time_ns=0, rng=rng)
    bench_point("warmup", warm, hit, miss, fprs, load_factor, once, syn_label)
    bench_real_pass(tuple(a[:warm] for a in stream), warm, fprs, load_factor, once, real_label)

    rows = []
    for n in bench["n_grid"]:
        print(f"Сетка: n = {n}")
        rows += bench_point("grid", n, hit, miss, fprs, load_factor, method, syn_label)
    print(f"Реальная n = {n_real}: синтетика")
    rows += bench_point("real_n", n_real, hit, miss, fprs, load_factor, method, syn_label)
    print("Реальный проход")
    rows += bench_real_pass(stream, n_real, fprs, load_factor, method, real_label)
    print("Хеширование")
    rows.append(bench_hashing(syn["hit_template"], bench["hashing_n"], seed, undefined, method))

    df = pd.DataFrame(rows).reindex(columns=list(COLUMNS))
    env = environment()
    for col in ENV_COLUMNS:
        df[col] = env[col]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--reports-dir", default=None, help="по умолчанию — paths.reports_dir конфига эксперимента")
    args = parser.parse_args()

    config_path = Path(args.config)
    bench = load_config(config_path)
    exp_config = load_experiment_config(config_path.parent / bench["experiment_config"])
    reports_dir = Path(args.reports_dir or exp_config["paths"]["reports_dir"])
    (reports_dir / FIG_SUBDIR).mkdir(parents=True, exist_ok=True)

    df = run_benchmark(bench, exp_config)
    out = reports_dir / bench["output"]
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[["section", "structure", "operation", "n", "eps", "ns_per_op_median", "mops_median",
                  "yes_share", "bytes", "bytes_min"]].to_string(index=False))
    print(f"Окружение: {', '.join(f'{c}={df[c].iat[0]}' for c in ENV_COLUMNS)}")
    print(f"Сохранено: {out}")
    print(f"График: {plot_benchmark(df, list(bench['fpr_grid']), reports_dir / FIG_SUBDIR / bench['figure'])}")


if __name__ == "__main__":
    main()
