# Spotify Playlist Pattern Miner — Closed Itemsets
**Team: DataMiners**

## Requirement Match (As Provided)

### Problem Statement

Identify "core" listening habits by mining frequent artist patterns within
user-curated playlists. To avoid redundant rules (e.g., if {Queen, Bowie, Floyd}
is frequent, then {Queen, Bowie} is also frequent), this project focuses on
Closed Itemsets so only the most complete, non-redundant patterns are used to
generate artist recommendations.

### Key Metrics

- Redundancy reduction
- Computational efficiency

### Dataset Suggestion

Spotify Million Playlist Dataset (AIcrowd/Kaggle).
Kaggle dataset used in this project:
https://www.kaggle.com/datasets/himanshuwagh/spotify-million

### How This Implementation Matches

- Uses Spotify MPD JSON slices from `./data`.
- Mines frequent patterns via FP-Growth.
- Extracts Closed Itemsets and reports redundancy reduction.
- Reports FP-Growth and closure extraction runtime (computational efficiency).
- Generates recommendations from discovered patterns.

Mine "core" artist listening habits from Spotify playlists using Closed Itemsets,
then recommend new artists based on discovered patterns.

---

## Project Pipeline

```
Playlists (JSON)
      │
      ▼
[1] Preprocess ── extract unique artists per playlist
      │
      ▼
[2] FP-Growth ── mine all frequent itemsets
      │
      ▼
[3] Closure Filter ── keep only closed itemsets  ← no redundancy
      │
      ▼
[4] Association Rules ── if {Queen, Bowie} → {Pink Floyd}
      │
      ▼
[5] Recommender ── suggest artists + explain why
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python main.py
```

---

## Using the Real Dataset

1. Download the **Spotify Million Playlist Dataset** from:
   - https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge  
      - OR Kaggle (used here): https://www.kaggle.com/datasets/himanshuwagh/spotify-million

2. Extract the ZIP — you'll get a folder of JSON slices.

3. In `main.py`, set the dataset folder path:
   ```python
   DATA_DIR   = "./data"   # ← path to your extracted folder
   ```

4. Tune `MAX_PLAYLISTS` to control how much data to load:
   ```python
   MAX_PLAYLISTS = 10_000   # quick test
   MAX_PLAYLISTS = 100_000  # full run (takes a few minutes)
   ```

---

## Key Parameters (in `main.py`)

| Parameter       | Default | Effect                                      |
|----------------|---------|---------------------------------------------|
| `MIN_SUPPORT`   | `0.02`  | Lower → more patterns, slower               |
| `MIN_CONFIDENCE`| `0.5`   | Minimum rule accuracy                       |
| `MIN_LIFT`      | `1.0`   | `> 1` means better than random association  |

### Rule Generation Note

Closed itemsets are used for compact pattern reporting and redundancy-reduction metrics.
Association rules are generated from **all frequent itemsets** (not closed-only itemsets),
because rule metrics such as confidence and lift require support values for many subsets
(antecedents/consequents) that may be absent in a closed-only table.

---

## Key Metrics (Project Requirements)

- **Redundancy Reduction** — percentage of frequent itemsets removed by closure  
  e.g., if FP-Growth finds 400 itemsets but only 80 are closed → 80% reduction

- **Computational Efficiency** — wall-clock time for both FP-Growth and closure extraction  
  Both are printed automatically after every run.

---

## Why Closed Itemsets?

| Approach              | Itemsets | Redundancy | Info Loss |
|-----------------------|----------|------------|-----------|
| All frequent          | Most     | High       | None      |
| **Closed (this project)** | **Fewer** | **None** | **None** |
| Maximal               | Fewest   | None       | Yes ⚠️    |

Closed itemsets are the sweet spot: they discard only the redundant subsets
(whose support is already captured by a superset), so no information is lost.

---

## Project Structure

```
spotify_pattern_miner/
├── main.py           ← full pipeline (run this)
├── requirements.txt
└── README.md
```
