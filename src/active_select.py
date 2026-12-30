import csv
import math
from pathlib import Path

FEATURES_PATH = Path("data/processed/features.csv")
WEAK_LABELS_PATH = Path("data/processed/weak_labels.csv")
OUT_PATH = Path("data/processed/active_queue_round1.csv")

FEATURE_COLS = ("mean", "std", "edge")
TOP_K = 100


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


def score_candidate(vec: list, centroids: dict) -> tuple:
    """Return top prediction, runner-up label, and margin (smaller => more uncertain)."""
    scored = sorted(
        ((label, euclidean_dist(vec, centroid)) for label, centroid in centroids.items()),
        key=lambda item: item[1],
    )
    best_label, best_dist = scored[0]
    runner_label, runner_dist = (scored[1] if len(scored) > 1 else (best_label, best_dist))
    margin = runner_dist - best_dist
    return best_label, runner_label, margin


def main() -> None:
    """Rank unlabeled_pool rows by margin and write Round 1 active labeling queue."""
    feat_rows = load_rows(FEATURES_PATH)
    weak_by_path = {}
    if WEAK_LABELS_PATH.exists():
        for row in load_rows(WEAK_LABELS_PATH):
            weak_by_path[row["path"]] = row

    seed_rows = [r for r in feat_rows if r["pool"] == "seed_labeled"]
    pool_rows = [r for r in feat_rows if r["pool"] == "unlabeled_pool"]

    stats = compute_normalization(seed_rows)
    centroids = fit_centroids(seed_rows, stats)

    ranked = []
    for row in pool_rows:
        vec = normalize_vec(row, stats)
        pred_label, runner_label, margin = score_candidate(vec, centroids)
        weak_row = weak_by_path.get(row["path"], {})
        ranked.append({
            "path": row["path"],
            "label": row["label"],  # kept for offline simulation evaluation only
            "pred_label": pred_label,
            "runner_up": runner_label,
            "margin": round(margin, 4),
            "weak_label": weak_row.get("weak_label", ""),
            "weak_agreement": weak_row.get("weak_agreement", ""),
        })

    ranked.sort(key=lambda item: item["margin"])
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "path",
        "label",
        "pred_label",
        "runner_up",
        "margin",
        "weak_label",
        "weak_agreement",
    ]
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ranked)

    top_slice = ranked[:TOP_K]
    top_errors = sum(1 for item in top_slice if item["pred_label"] != item["label"])
    pool_errors = sum(1 for item in ranked if item["pred_label"] != item["label"])

    print(f"Ranked {len(ranked)} unlabeled pool images -> {OUT_PATH}")
    print(
        f"Top-{TOP_K} error rate: {top_errors}/{TOP_K} ({top_errors/TOP_K:.1%}) "
        f"vs overall pool: {pool_errors}/{len(ranked)} ({pool_errors/len(ranked):.1%})"
    )


if __name__ == "__main__":
    main()
