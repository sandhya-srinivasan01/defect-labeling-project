import csv
from pathlib import Path

IN_PATH = Path("data/processed/features.csv")
OUT_PATH = Path("data/processed/weak_labels.csv")


def rule_votes(row: dict) -> dict:
    mean = float(row["mean"])
    std = float(row["std"])
    edge = float(row["edge"])

    return {
        "brightness_rule": "patches" if mean > 145 else ("rolled-in_scale" if mean < 90 else "crazing"),
        "contrast_rule": "scratches" if std > 55 else ("inclusion" if std < 32 else "pitted_surface"),
        "edge_rule": "crazing" if edge > 28 else ("patches" if edge < 14 else "inclusion"),
    }


def main() -> None:
    with IN_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))

    output_rows = []
    for row in rows:
        votes = rule_votes(row)
        counts = {}
        for label in votes.values():
            counts[label] = counts.get(label, 0) + 1

        top_label, top_votes = max(counts.items(), key=lambda item: item[1])
        agreement = round(top_votes / len(votes), 2)

        output_rows.append({
            **row,
            "weak_label": top_label,
            "weak_agreement": agreement,
            "votes": "|".join(f"{k}:{v}" for k, v in votes.items()),
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(output_rows[0].keys())
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    pool_rows = [r for r in output_rows if r["pool"] == "unlabeled_pool"]
    high_conf = sum(1 for r in pool_rows if float(r["weak_agreement"]) >= 0.67)
    print(f"Wrote {len(output_rows)} rows to {OUT_PATH}")
    print(f"Unlabeled pool high-agreement pseudo-labels: {high_conf}/{len(pool_rows)}")


if __name__ == "__main__":
    main()
