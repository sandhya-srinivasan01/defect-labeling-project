import csv
import math
from pathlib import Path

FEATURES_PATH = Path("data/processed/features.csv")
METRICS_PATH = Path("data/processed/baseline_metrics.csv")
PREDS_PATH = Path("data/processed/baseline_val_preds.csv")

FEATURE_COLS = ("mean", "std", "edge")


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


def fit_centroids(seed_rows: list, stats: dict) -> dict:
    """Compute mean feature vectors per defect class from seed rows."""
    buckets = {}
    for row in seed_rows:
        vec = normalize_vec(row, stats)
        buckets.setdefault(row["label"], []).append(vec)

    centroids = {}
    for label, vecs in buckets.items():
        dim = len(vecs[0])
        centroids[label] = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
    return centroids


def predict_with_margin(vec: list, centroids: dict) -> tuple:
    """Predict nearest class and distance margin to the runner-up centroid."""
    scored = sorted(
        ((label, euclidean_dist(vec, centroid)) for label, centroid in centroids.items()),
        key=lambda item: item[1],
    )
    best_label, best_dist = scored[0]
    second_dist = scored[1][1] if len(scored) > 1 else best_dist
    # Larger margin => closer to one class than the runner-up; smaller => more uncertain
    margin = second_dist - best_dist
    return best_label, best_dist, margin


def main() -> None:
    """Train centroids on seed data, evaluate on validation, and save outputs."""
    rows = load_rows(FEATURES_PATH)
    seed_rows = [r for r in rows if r["pool"] == "seed_labeled"]
    val_rows = [r for r in rows if r["pool"] == "val_test"]

    stats = compute_normalization(seed_rows)
    centroids = fit_centroids(seed_rows, stats)

    correct = 0
    pred_rows = []
    for row in val_rows:
        vec = normalize_vec(row, stats)
        pred_label, dist, margin = predict_with_margin(vec, centroids)
        is_correct = int(pred_label == row["label"])
        correct += is_correct
        pred_rows.append({
            "path": row["path"],
            "label": row["label"],
            "pred_label": pred_label,
            "correct": is_correct,
            "dist": round(dist, 4),
            "margin": round(margin, 4),
        })

    acc = correct / len(val_rows) if val_rows else 0.0

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "n_train_seed", "n_val", "accuracy"])
        writer.writeheader()
        writer.writerow({
            "split": "val_test",
            "n_train_seed": len(seed_rows),
            "n_val": len(val_rows),
            "accuracy": round(acc, 4),
        })

    with PREDS_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "label", "pred_label", "correct", "dist", "margin"]
        )
        writer.writeheader()
        writer.writerows(pred_rows)

    print(f"Seed-only centroid baseline val accuracy: {correct}/{len(val_rows)} ({acc:.1%})")
    print(f"Saved metrics to {METRICS_PATH} and predictions to {PREDS_PATH}")


if __name__ == "__main__":
    main()
