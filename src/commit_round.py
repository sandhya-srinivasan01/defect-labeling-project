import csv
from pathlib import Path

BUDGET_PATH = Path("data/processed/manifest_budget.csv")
QUEUE_PATH = Path("data/processed/active_queue_round1.csv")
OUT_PATH = Path("data/processed/manifest_budget_round1.csv")
BUDGET_K = 100


def main() -> None:
    """Promote top-K queued paths from unlabeled_pool to round1_labeled."""
    with QUEUE_PATH.open(newline="") as f:
        queue_rows = list(csv.DictReader(f))
    selected_paths = {r["path"] for r in queue_rows[:BUDGET_K]}

    with BUDGET_PATH.open(newline="") as f:
        budget_rows = list(csv.DictReader(f))

    updated = []
    promoted = 0
    for row in budget_rows:
        pool = row["pool"]
        if pool == "unlabeled_pool" and row["path"] in selected_paths:
            pool = "round1_labeled"
            promoted += 1
        updated.append({**row, "pool": pool})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "path", "pool"])
        writer.writeheader()
        writer.writerows(updated)

    print(f"Promoted {promoted} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
