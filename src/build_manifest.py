import csv
from pathlib import Path

RAW_ROOT = Path("data/raw/NEU-DET")
OUT_PATH = Path("data/processed/manifest.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_rows(root: Path) -> list:
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        parts = path.relative_to(root).parts
        if len(parts) < 4:
            continue
        split, _, label = parts[0], parts[1], parts[2]
        rows.append({"split": split, "label": label, "path": str(path)})
    return rows


def main() -> None:
    rows = collect_rows(RAW_ROOT)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "path"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
