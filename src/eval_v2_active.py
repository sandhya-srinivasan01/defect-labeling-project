import csv
import math
import random
from pathlib import Path

FEATURES_V2_PATH = Path("data/processed/features_v2.csv")
OUT_METRICS_PATH = Path("data/processed/eval_v2_metrics.csv")
OUT_QUEUE_PATH = Path("data/processed/active_queue_round2.csv")

FEATURE_COLS = (
    "mean",
    "std",
    "edge_h",
    "edge_v",
    "grad_ratio",
    "q_tl_mean",
    "q_tr_mean",
    "q_bl_mean",
    "q_br_mean",
    "q_tl_std",
    "q_tr_std",
    "q_bl_std",
    "q_br_std",
)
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


def score_margin(vec: list, centroids: dict) -> tuple:
    """Return top prediction, runner-up label, and margin."""
    scored = sorted(
        ((label, euclidean_dist(vec, centroid)) for label, centroid in centroids.items()),
        key=lambda item: item[1],
    )
    best_label, best_dist = scored[0]
    runner_label, runner_dist = scored[1] if len(scored) > 1 else (best_label, best_dist)
    return best_label, runner_label, runner_dist - best_dist


def evaluate_val(train_rows: list, val_rows: list) -> float:
    """Train centroids on train_rows and return accuracy on val_rows."""
    stats = compute_normalization(train_rows)
    centroids = fit_centroids(train_rows, stats)
    correct = sum(
        1
        for row in val_rows
        if score_margin(normalize_vec(row, stats), centroids)[0] == row["label"]
    )
    return correct / len(val_rows) if val_rows else 0.0


def main() -> None:
    """Evaluate v2 stages, random +K control, and export Round 2 queue."""
    rows = load_rows(FEATURES_V2_PATH)
    seed_rows = [r for r in rows if r["pool"] == "seed_labeled"]
    round1_rows = [r for r in rows if r["pool"] == "round1_labeled"]
    pool_rows = [r for r in rows if r["pool"] == "unlabeled_pool"]
    val_rows = [r for r in rows if r["pool"] == "val_test"]

    stage1_train = seed_rows
    stage2_train = seed_rows + round1_rows

    acc_seed = evaluate_val(stage1_train, val_rows)
    acc_round1 = evaluate_val(stage2_train, val_rows)

    # Rank remaining unlabeled_pool using Stage 2 centroids
    stats = compute_normalization(stage2_train)
    centroids = fit_centroids(stage2_train, stats)

    ranked = []
    for row in pool_rows:
        vec = normalize_vec(row, stats)
        pred_label, runner_label, margin = score_margin(vec, centroids)
        ranked.append({
            "path": row["path"],
            "label": row["label"],
            "pred_label": pred_label,
            "runner_up": runner_label,
            "margin": round(margin, 4),
        })
    ranked.sort(key=lambda item: item["margin"])
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank

    OUT_QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_QUEUE_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["rank", "path", "label", "pred_label", "runner_up", "margin"]
        )
        writer.writeheader()
        writer.writerows(ranked)

    top_k = ranked[:BUDGET_K]
    active_added = [r for r in pool_rows if r["path"] in {x["path"] for x in top_k}]
    acc_round2_active = evaluate_val(stage2_train + active_added, val_rows)

    rng = random.Random(RANDOM_SEED)
    rand_scores = []
    for _ in range(5):
        sample = rng.sample(pool_rows, k=min(BUDGET_K, len(pool_rows)))
        rand_scores.append(evaluate_val(stage2_train + sample, val_rows))
    acc_round2_random = sum(rand_scores) / len(rand_scores)

    results = [
        {"stage": "v2_seed_only", "n_labeled": len(stage1_train), "val_accuracy": round(acc_seed, 4)},
        {"stage": "v2_plus_round1_active", "n_labeled": len(stage2_train), "val_accuracy": round(acc_round1, 4)},
        {"stage": "v2_round2_random_plus_100", "n_labeled": len(stage2_train) + BUDGET_K, "val_accuracy": round(acc_round2_random, 4)},
        {"stage": "v2_round2_active_plus_100", "n_labeled": len(stage2_train) + BUDGET_K, "val_accuracy": round(acc_round2_active, 4)},
    ]

    with OUT_METRICS_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "n_labeled", "val_accuracy"])
        writer.writeheader()
        writer.writerows(results)

    top_err = sum(1 for item in top_k if item["pred_label"] != item["label"])
    pool_err = sum(1 for item in ranked if item["pred_label"] != item["label"])
    for r in results:
        print(f"{r['stage']:<28} | labeled={r['n_labeled']:<4} | val_acc={r['val_accuracy']:.1%}")
    print(f"Round 2 Top-{BUDGET_K} error rate: {top_err}/{BUDGET_K} ({top_err/BUDGET_K:.1%}) vs pool {pool_err}/{len(ranked)} ({pool_err/len(ranked):.1%})")
    print(f"Saved metrics to {OUT_METRICS_PATH} and queue to {OUT_QUEUE_PATH}")


if __name__ == "__main__":
    main()
