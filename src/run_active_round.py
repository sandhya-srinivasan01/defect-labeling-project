import csv
import math
import random
from pathlib import Path

FEATURES_PATH = Path("data/processed/features.csv")
QUEUE_PATH = Path("data/processed/active_queue_round1.csv")
OUT_METRICS_PATH = Path("data/processed/active_round1_comparison.csv")

FEATURE_COLS = ("mean", "std", "edge")
BUDGET_K = 100
RANDOM_SEED = 42


def load_rows(path: Path) -> list:
    """Load CSV rows as dictionaries."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compute_normalization(rows: list) -> dict:
    """Compute per-feature mean and standard deviation for z-score scaling."""
    stats = {}
    for col in FEATURE_COLS:
        vals = [float(r[col]) for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var) if var > 0 else 1.0
        stats[col] = (mean, std)
    return stats


def normalize_vec(row: dict, stats: dict) -> list:
    """Return a normalized feature vector for one row."""
    return [(float(row[col]) - stats[col][0]) / stats[col][1] for col in FEATURE_COLS]


def euclidean_dist(a: list, b: list) -> float:
    """Compute Euclidean distance between two equal-length vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def fit_centroids(train_rows: list, stats: dict) -> dict:
    """Compute mean feature vectors per defect class."""
    buckets = {}
    for row in train_rows:
        vec = normalize_vec(row, stats)
        buckets.setdefault(row["label"], []).append(vec)

    centroids = {}
    for label, vecs in buckets.items():
        dim = len(vecs[0])
        centroids[label] = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
    return centroids


def evaluate_val(train_rows: list, val_rows: list) -> float:
    """Train centroids on train_rows and return accuracy on val_rows."""
    stats = compute_normalization(train_rows)
    centroids = fit_centroids(train_rows, stats)

    correct = 0
    for row in val_rows:
        vec = normalize_vec(row, stats)
        pred_label = min(
            centroids.items(), key=lambda item: euclidean_dist(vec, item[1])
        )[0]
        if pred_label == row["label"]:
            correct += 1
    return correct / len(val_rows) if val_rows else 0.0


def main() -> None:
    """Run seed-only, random +K, and uncertainty +K evaluations and save results."""
    feat_rows = load_rows(FEATURES_PATH)
    queue_rows = load_rows(QUEUE_PATH)

    seed_rows = [r for r in feat_rows if r["pool"] == "seed_labeled"]
    pool_rows = [r for r in feat_rows if r["pool"] == "unlabeled_pool"]
    val_rows = [r for r in feat_rows if r["pool"] == "val_test"]
    pool_by_path = {r["path"]: r for r in pool_rows}

    # 1. Seed-only baseline
    acc_seed = evaluate_val(seed_rows, val_rows)

    # 2. Uncertainty top-K acquisition
    active_paths = {r["path"] for r in queue_rows[:BUDGET_K]}
    active_added = [pool_by_path[p] for p in active_paths if p in pool_by_path]
    acc_active = evaluate_val(seed_rows + active_added, val_rows)

    # 3. Random +K baseline (averaged over 5 seeds to reduce luck)
    rng = random.Random(RANDOM_SEED)
    random_accs = []
    for _ in range(5):
        rand_added = rng.sample(pool_rows, k=min(BUDGET_K, len(pool_rows)))
        random_accs.append(evaluate_val(seed_rows + rand_added, val_rows))
    acc_random = sum(random_accs) / len(random_accs)

    results = [
        {"strategy": "seed_only", "n_labeled": len(seed_rows), "val_accuracy": round(acc_seed, 4)},
        {"strategy": f"random_plus_{BUDGET_K}", "n_labeled": len(seed_rows) + BUDGET_K, "val_accuracy": round(acc_random, 4)},
        {"strategy": f"uncertainty_plus_{BUDGET_K}", "n_labeled": len(seed_rows) + BUDGET_K, "val_accuracy": round(acc_active, 4)},
    ]

    OUT_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_METRICS_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["strategy", "n_labeled", "val_accuracy"])
        writer.writeheader()
        writer.writerows(results)

    for row in results:
        print(f"{row['strategy']:<22} | labeled={row['n_labeled']:<4} | val_acc={row['val_accuracy']:.1%}")
    print(f"Saved comparison to {OUT_METRICS_PATH}")


if __name__ == "__main__":
    main()
