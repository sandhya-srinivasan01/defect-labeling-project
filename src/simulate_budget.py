import csv
import random
from pathlib import Path

IN_PATH = Path("data/processed/manifest.csv")
OUT_PATH = Path("data/processed/manifest_budget.csv")
SEED_FRACTION = 0.20
RANDOM_SEED = 42


def main() -> None:
    rng = random.Random(RANDOM_SEED)

    with IN_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))

    by_class = {}
    for row in rows:
        if row["split"] == "train":
            by_class.setdefault(row["label"], []).append(row["path"])

    seed_paths = set()
    for paths in by_class.values():
        shuffled = list(paths)
        rng.shuffle(shuffled)
        keep_n = max(1, int(SEED_FRACTION * len(shuffled)))
        seed_paths.update(shuffled[:keep_n])

    budget_rows = []
    counts = {}
    for row in rows:
        if row["split"] != "train":
            pool = "val_test"
        elif row["path"] in seed_paths:
            pool = "seed_labeled"
        else:
            pool = "unlabeled_pool"

        enriched = {**row, "pool": pool}
        budget_rows.append(enriched)
        key = (row["split"], pool)
        counts[key] = counts.get(key, 0) + 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "path", "pool"])
        writer.writeheader()
        writer.writerows(budget_rows)

    print(f"Wrote {len(budget_rows)} rows to {OUT_PATH}")
    print("Counts:", counts)


if __name__ == "__main__":
    main()
