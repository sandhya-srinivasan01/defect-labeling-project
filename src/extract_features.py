import csv
import math
from pathlib import Path
from PIL import Image

MANIFEST_PATH = Path("data/processed/manifest_budget_round1.csv")
FALLBACK_MANIFEST_PATH = Path("data/processed/manifest_budget.csv")
OUT_PATH = Path("data/processed/features_v2.csv")

FIELDNAMES = [
    "split",
    "label",
    "path",
    "pool",
    "w",
    "h",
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
]


def _mean_std(values: list) -> tuple:
    """Compute mean and population standard deviation for a numeric sequence."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def compute_stats(image_path: Path) -> dict:
    """Compute global, quadrant, and directional edge features for one image."""
    with Image.open(image_path) as im:
        gray = im.convert("L")
        width, height = gray.size
        pixels = list(gray.getdata())

    mean, std = _mean_std(pixels)

    # Horizontal and vertical adjacent-pixel differences
    h_diffs = []
    v_diffs = []
    for y in range(height):
        row_offset = y * width
        for x in range(width):
            idx = row_offset + x
            val = pixels[idx]
            if x + 1 < width:
                h_diffs.append(abs(pixels[idx + 1] - val))
            if y + 1 < height:
                v_diffs.append(abs(pixels[idx + width] - val))

    edge_h = sum(h_diffs) / len(h_diffs) if h_diffs else 0.0
    edge_v = sum(v_diffs) / len(v_diffs) if v_diffs else 0.0
    grad_ratio = (edge_h + 1e-6) / (edge_v + 1e-6)

    # 2x2 spatial quadrants
    mid_x = width // 2
    mid_y = height // 2
    quads = {"tl": [], "tr": [], "bl": [], "br": []}
    for y in range(height):
        row_offset = y * width
        top = y < mid_y
        for x in range(width):
            left = x < mid_x
            key = ("t" if top else "b") + ("l" if left else "r")
            quads[key].append(pixels[row_offset + x])

    q_stats = {}
    for key in ("tl", "tr", "bl", "br"):
        q_mean, q_std = _mean_std(quads[key])
        q_stats[f"q_{key}_mean"] = round(q_mean, 2)
        q_stats[f"q_{key}_std"] = round(q_std, 2)

    return {
        "w": width,
        "h": height,
        "mean": round(mean, 2),
        "std": round(std, 2),
        "edge_h": round(edge_h, 2),
        "edge_v": round(edge_v, 2),
        "grad_ratio": round(grad_ratio, 4),
        **q_stats,
    }


def main() -> None:
    """Read the latest budget manifest and write v2 spatial/texture features."""
    source_path = MANIFEST_PATH if MANIFEST_PATH.exists() else FALLBACK_MANIFEST_PATH
    with source_path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    feature_rows = []
    for row in rows:
        stats = compute_stats(Path(row["path"]))
        feature_rows.append({**row, **stats})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(feature_rows)

    print(f"Source manifest: {source_path}")
    print(f"Wrote {len(feature_rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
