import csv
import math
from pathlib import Path

V1_PATH = Path("data/processed/features.csv")
V2_PATH = Path("data/processed/features_v2.csv")
OUT_CLASSES_PATH = Path("data/processed/error_analysis_per_class.csv")
OUT_CM_V1_PATH = Path("data/processed/confusion_matrix_v1.csv")
OUT_CM_V2_PATH = Path("data/processed/confusion_matrix_v2.csv")

V1_COLS = ("mean", "std", "edge")
V2_COLS = (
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


def load_rows(path: Path) -> list:
    """Load CSV rows as dictionaries."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fit_norm(rows: list, cols: tuple) -> dict:
    """Compute per-feature mean and standard deviation for z-score scaling."""
    stats = {}
    for col in cols:
        vals = [float(r[col]) for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(var) if var > 0 else 1.0
        stats[col] = (mean, std)
    return stats


def vec_norm(row: dict, cols: tuple, stats: dict) -> list:
    """Return a z-scored feature vector."""
    return [(float(row[c]) - stats[c][0]) / stats[c][1] for c in cols]


def dist(a: list, b: list) -> float:
    """Compute Euclidean distance between two equal-length vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def predict_split(rows: list, cols: tuple) -> tuple:
    """Train centroids on seed_labeled and return validation predictions and labels."""
    train_rows = [r for r in rows if r["pool"] == "seed_labeled"]
    val_rows = [r for r in rows if r["pool"] == "val_test"]

    stats = fit_norm(train_rows, cols)
    buckets = {}
    for r in train_rows:
        buckets.setdefault(r["label"], []).append(vec_norm(r, cols, stats))

    centroids = {
        lbl: [sum(v[i] for v in vecs) / len(vecs) for i in range(len(cols))]
        for lbl, vecs in buckets.items()
    }

    preds = []
    labels = []
    for r in val_rows:
        v = vec_norm(r, cols, stats)
        pred = min(centroids.items(), key=lambda item: dist(v, item[1]))[0]
        preds.append(pred)
        labels.append(r["label"])
    return labels, preds


def write_confusion_matrix(labels: list, preds: list, classes: list, out_path: Path) -> dict:
    """Write a row-normalized/count confusion matrix CSV and return top off-diagonals."""
    matrix = {true_lbl: {pred_lbl: 0 for pred_lbl in classes} for true_lbl in classes}
    for true_lbl, pred_lbl in zip(labels, preds):
        matrix[true_lbl][pred_lbl] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true_label"] + classes)
        for true_lbl in classes:
            writer.writerow([true_lbl] + [matrix[true_lbl][p] for p in classes])

    off_diag = []
    for t in classes:
        for p in classes:
            if t != p and matrix[t][p] > 0:
                off_diag.append((matrix[t][p], t, p))
    off_diag.sort(reverse=True)
    return {"matrix": matrix, "top_confusions": off_diag[:5]}


def main() -> None:
    """Run v1 vs v2 error analysis on the validation split."""
    v1_rows = load_rows(V1_PATH)
    v2_rows = load_rows(V2_PATH)

    y_true, y_v1 = predict_split(v1_rows, V1_COLS)
    y_true_2, y_v2 = predict_split(v2_rows, V2_COLS)
    assert y_true == y_true_2, "Validation row ordering mismatch between v1 and v2"

    classes = sorted(set(y_true))
    cm_v1 = write_confusion_matrix(y_true, y_v1, classes, OUT_CM_V1_PATH)
    cm_v2 = write_confusion_matrix(y_true, y_v2, classes, OUT_CM_V2_PATH)

    per_class_rows = []
    print(f"{'class':<18} | {'v1_acc':>7} | {'v2_acc':>7} | {'delta':>7}")
    print("-" * 49)
    for lbl in classes:
        idxs = [i for i, y in enumerate(y_true) if y == lbl]
        n = len(idxs)
        acc_v1 = sum(1 for i in idxs if y_v1[i] == lbl) / n
        acc_v2 = sum(1 for i in idxs if y_v2[i] == lbl) / n
        delta = acc_v2 - acc_v1
        per_class_rows.append({
            "label": lbl,
            "n_val": n,
            "v1_acc": round(acc_v1, 4),
            "v2_acc": round(acc_v2, 4),
            "delta": round(delta, 4),
        })
        print(f"{lbl:<18} | {acc_v1:>6.1%} | {acc_v2:>6.1%} | {delta:>+6.1%}")

    OUT_CLASSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CLASSES_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["label", "n_val", "v1_acc", "v2_acc", "delta"]
        )
        writer.writeheader()
        writer.writerows(per_class_rows)

    print("\nTop v1 confusions (count, true -> pred):", cm_v1["top_confusions"])
    print("Top v2 confusions (count, true -> pred):", cm_v2["top_confusions"])
    print(f"Saved per-class table to {OUT_CLASSES_PATH}")


if __name__ == "__main__":
    main()
