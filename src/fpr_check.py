"""Стоп-критерий FPR фильтров Блума (бэклог bloom, задача 7): фактический FPR на eval-части
сплита против теоретического fill^k, а не против ε.

* F (на eval заморожен): единица наблюдения — различные ключи среди отрицательных запросов eval.
  Строки одного ключа получают один и тот же ответ и не независимы. Доля ложноположительных
  ключей должна лежать в двустороннем интервале Bin(n_keys, fill^k).
* S (дозаполняется на eval): построчный FPR не выше верхней границы интервала fill^k
  на конце прохода.

Интервал — квантили Bin(n, fill^k) уровней α/2 и 1 − α/2, деленные на n; α — уровень
из fpr_check (base.yaml) с поправкой на общее число проверок прогона."""

import numpy as np
import pandas as pd
from scipy.stats import binom

from src.capacity import LABELED_FAMILIES
from src.filter_pass import FilterPass
from src.hashing import FilterHashes

(_F,) = LABELED_FAMILIES

CORRECTIONS = ("bonferroni",)
OUTPUT_COLUMNS = (
    "split", "filter", "family", "key", "m", "k", "fill", "fill_k", "unit", "n", "n_fp", "rate",
    "lo", "hi", "alpha", "n_checks", "n_negative_rows", "n_fp_rows", "passed",
)

# Счетчики прохода, которые должны совпасть с filters_<split>.csv прогона: проверка идет
# на том же проходе, на котором обучалась модель.
_SAVED_COUNTERS = ("n_inserts", "n_new", "n_queries_eval", "n_negatives_eval", "n_false_positives_eval")
_FILL_ATOL = 1e-15   # fill в CSV теряет последний знак float64


def check_against_saved(metrics: pd.DataFrame, saved: pd.DataFrame, split: str) -> None:
    """metrics — FilterPass.metrics; saved — filters_<split>.csv прогона."""
    got, exp = metrics.set_index("filter"), saved.set_index("filter")
    if set(got.index) != set(exp.index):
        raise ValueError(f"[{split}] фильтры прохода {sorted(got.index)} != сохраненным {sorted(exp.index)}")
    for name in got.index:
        diff = {c: (got.at[name, c], exp.at[name, c]) for c in _SAVED_COUNTERS if got.at[name, c] != exp.at[name, c]}
        if not np.isclose(got.at[name, "fill"], exp.at[name, "fill"], rtol=0, atol=_FILL_ATOL, equal_nan=True):
            diff["fill"] = (got.at[name, "fill"], exp.at[name, "fill"])
        if diff:
            raise ValueError(f"[{split}] {name}: проход не совпадает с сохраненным (пересчитано, сохранено): {diff}")


def split_fpr_counts(result: FilterPass, hashes: FilterHashes, eval_mask: np.ndarray, split: str) -> pd.DataFrame:
    """Строка на фильтр: n и FP на eval-части в единицах критерия (F — ключи, S — строки).
    result — проход bloom (нужна теневая точная структура), hashes — поток прохода."""
    if not result.truth:
        raise ValueError("проверка FPR — только для прохода bloom (нет ответов теневой точной структуры)")
    rows = []
    for m in result.metrics.to_dict("records"):
        name = (m["family"], m["key"])
        answers, truth = result.answers[name], result.truth[name]
        end = answers.shape[0]
        h1, h2, defined = (a[:end] for a in hashes.filters[name])
        negative = defined & eval_mask[:end] & ~truth
        fp = answers[negative]

        if m["family"] == _F:
            per_key = (
                pd.DataFrame({"h1": h1[negative], "h2": h2[negative], "fp": fp})
                .groupby(["h1", "h2"])["fp"]
                .agg(["min", "max"])
            )
            if (per_key["min"] != per_key["max"]).any():
                raise ValueError(f"[{split}] {m['filter']}: ответ F по ключу на eval непостоянен — F не заморожен")
            unit, n, n_fp = "keys", len(per_key), int(per_key["max"].sum())
        else:
            unit, n, n_fp = "rows", int(negative.sum()), int(fp.sum())

        rows.append(
            {
                "split": split,
                "filter": m["filter"],
                "family": m["family"],
                "key": m["key"],
                "m": m["m"],
                "k": m["k"],
                "fill": m["fill"],
                "unit": unit,
                "n": n,
                "n_fp": n_fp,
                "n_negative_rows": int(negative.sum()),
                "n_fp_rows": int(fp.sum()),
            }
        )
    return pd.DataFrame(rows)


def apply_verdicts(counts: pd.DataFrame, config: dict) -> pd.DataFrame:
    """counts — split_fpr_counts по всем сплитам прогона; число проверок — число строк."""
    check = config["fpr_check"]
    if check["correction"] not in CORRECTIONS:
        raise ValueError(f"fpr_check.correction = {check['correction']!r}: поддерживаются {list(CORRECTIONS)}")
    if (counts["n"] == 0).any():
        raise ValueError(f"нет отрицательных запросов на eval: {counts.loc[counts['n'] == 0, ['split', 'filter']].values.tolist()}")

    t = counts.copy()
    n_checks = len(t)
    alpha = check["alpha"] / n_checks
    t["fill_k"] = t["fill"] ** t["k"]
    t["rate"] = t["n_fp"] / t["n"]
    t["lo"] = binom.ppf(alpha / 2, t["n"], t["fill_k"]) / t["n"]
    t["hi"] = binom.ppf(1 - alpha / 2, t["n"], t["fill_k"]) / t["n"]
    t["alpha"] = alpha
    t["n_checks"] = n_checks
    two_sided = (t["rate"] >= t["lo"]) & (t["rate"] <= t["hi"])
    t["passed"] = np.where(t["family"] == _F, two_sided, t["rate"] <= t["hi"])
    return t[list(OUTPUT_COLUMNS)]
