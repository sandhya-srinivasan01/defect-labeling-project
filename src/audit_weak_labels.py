import csv
from pathlib import Path

IN_PATH = Path("data/processed/weak_labels.csv")
OUT_REPORT = Path("data/processed/weak_label_audit.csv")


def main() -> None:
    with IN_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))

    known_rows = [r for r in rows if r["pool"] in {"seed_labeled", "val_test"}]
    total_known = len(known_rows)
    correct_known = sum(1 for r in known_rows if r["weak_label"] == r["label"])

    high_conf_known = [r for r in known_rows if float(r["weak_agreement"]) >= 0.67]
    correct_hc = sum(1 for r in high_conf_known if r["weak_label"] == r["label"])

    per_class = {}
    for r in known_rows:
        lbl = r["label"]
        stats = per_class.setdefault(lbl, {"total": 0, "correct": 0})
        stats["total"] += 1
        if r["weak_label"] == lbl:
            stats["correct"] += 1

    report_rows = []
    for lbl in sorted(per_class):
        t = per_class[lbl]["total"]
        c = per_class[lbl]["correct"]
        acc = round(c / t, 3) if t else 0.0
        report_rows.append({"label": lbl, "correct": c, "total": t, "weak_acc": acc})

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with OUT_REPORT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "correct", "total", "weak_acc"])
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"Known-label weak accuracy: {correct_known}/{total_known} ({correct_known/total_known:.1%})")
    if high_conf_known:
        print(
            f"High-agreement known accuracy: {correct_hc}/{len(high_conf_known)} "
            f"({correct_hc/len(high_conf_known):.1%})"
        )
    print(f"Saved per-class audit to {OUT_REPORT}")


if __name__ == "__main__":
    main()
