# Self-Improving Defect Labeling & Active Learning Pipeline (NEU-DET)

## Overview
Built a local, reproducible data-curation, weak-supervision auditing, and active-learning pipeline on the NEU Surface Defect Database (1,800 images across 6 classes: 288 seed-labeled train, 1,152 unlabeled pool, 360 validation).

## Architecture
- `src/build_manifest.py`: Indexes raw images into `data/processed/manifest.csv`.
- `src/simulate_budget.py`: Creates stratified budget splits (`manifest_budget.csv`).
- `src/extract_features.py`: Extracts grayscale statistics (v1: 3 features) and 2x2 quadrant + directional gradient features (v2: 13 features).
- `src/weak_labels.py` & `src/audit_weak_labels.py`: Generates heuristic weak labels and audits noise before training.
- `src/train_baseline.py`: Nearest-centroid baseline with margin scoring.
- `src/active_select.py`, `src/run_active_round.py`, `src/commit_round.py`: Margin-based active acquisition, random-sampling controls, and versioned budget commits (`manifest_budget_round1.csv`).
- `src/eval_v2_active.py` & `src/error_analysis.py`: Multi-round v2 evaluation, per-class deltas, and confusion matrices.

## Key Findings & Failure Modes
1. **Weak-label gate prevented noise injection:** Rule-based weak labels achieved **19.6%** overall accuracy (127/648) and **16.5%** on high-agreement items (33/200), so they were quarantined rather than used as pseudo-labels.
2. **Active learning beat random sampling on v1:** Adding 100 margin-selected images raised validation accuracy from **65.8%** (288 labels) to **69.7%** (388 labels), vs. **66.0%** for a 5-seed random control (+3.7 pp over random).
3. **Feature-engineering trade-off in v2:** Expanding to 13 spatial/gradient features lowered seed validation accuracy from **65.8%** to **56.9%**. Error analysis showed `rolled-in_scale` improved (**0.0% → 23.3%**), while `scratches` collapsed (**71.7% → 5.0%**), shifting into `inclusion` (31) and `rolled-in_scale` (26).
4. **Round 2 diminishing returns:** At 488 labels on v2, active selection (**61.7%**) and random sampling (**61.2%**) converged despite **56.0%** hard-example enrichment in the top-100 queue.

## Next Iterations
- Replace unweighted nearest-centroid scoring with a regularized linear/margin classifier or frozen vision embeddings on the same split.
- Add a single CLI runner and pinned `requirements.txt` for one-command reproduction.
