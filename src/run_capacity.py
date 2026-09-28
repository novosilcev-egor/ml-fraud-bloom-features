"""Емкости фильтров (бэклог bloom, задача 4): train/test → слой 1 → хеши (кеш) → n.
Выход: reports/bloom_capacity.csv. Емкости не зависят от ε и структуры — таблица одна
на все конфиги bloom/exact (при одинаковых ключах и фильтрах)."""

import argparse
from pathlib import Path

from src.capacity import capacity_table
from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.hashing import load_or_build_hashes

DEFAULT_EXPERIMENT_CONFIG = "configs/exact.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_EXPERIMENT_CONFIG)
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    hashes, frames = {}, {}
    for part in ("train", "test"):
        print(f"Загружаю {part}...")
        frames[part] = build_candidate_features(sort_by_transaction_dt(load_split(config, part)), config)
        hashes[part] = load_or_build_hashes(frames[part], config, part)
        print(f"{part}: {frames[part].shape}")

    is_fraud = frames["train"][config["features"]["target"]].to_numpy()
    table = capacity_table(hashes["train"], hashes["test"], is_fraud, config)

    out_path = reports_dir / "bloom_capacity.csv"
    table.to_csv(out_path, index=False)
    print(table.to_string(index=False))
    print(f"Сохранено: {out_path}")


if __name__ == "__main__":
    main()
