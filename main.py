"""
=============================================================
  Spotify Playlist Pattern Miner — Closed Itemsets
  Team: DataMiners
=============================================================
  Pipeline:
    1. Load & Preprocess  →  artist sequences per playlist
    2. FP-Growth          →  all frequent itemsets
    3. Closure Filter     →  keep only closed itemsets
    4. Rule Generation    →  association rules
    5. Recommender        →  artist suggestions + explanations

    Uses REAL Spotify MPD JSON slices from DATA_DIR.
=============================================================
"""

import json
import os
import time

import pandas as pd
from collections import defaultdict
from mlxtend.frequent_patterns import fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder


# ─────────────────────────────────────────────────────────────
# STEP 1 — DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────

def load_spotify_dataset(data_dir: str, max_playlists: int = 50_000) -> list[list[str]]:
    """
    Load the Spotify Million Playlist Dataset (MPD).

    The MPD consists of JSON slice files named:
        mpd.slice.0-999.json, mpd.slice.1000-1999.json, …

    Each file contains a list of playlists. Each playlist has a
    'tracks' list where each track has an 'artist_name' field.

    Download from: https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge
    or Kaggle mirror.

    Returns a list of transactions — each transaction is an
    ordered list of unique artists appearing in that playlist.
    """
    transactions = []

    for filename in sorted(os.listdir(data_dir)):
        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(data_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        for playlist in data["playlists"]:
            # Preserve order, deduplicate artists
            seen = {}
            for track in playlist["tracks"]:
                artist = track["artist_name"].strip()
                if artist not in seen:
                    seen[artist] = True
            artists = list(seen.keys())

            if len(artists) >= 2:          # skip single-artist playlists
                transactions.append(artists)

            if len(transactions) >= max_playlists:
                break

        if len(transactions) >= max_playlists:
            break

    print(f"✔  Loaded {len(transactions):,} playlists from {data_dir}")
    return transactions


# ─────────────────────────────────────────────────────────────
# STEP 2 — FREQUENT ITEMSET MINING  (FP-Growth)
# ─────────────────────────────────────────────────────────────

def mine_frequent_itemsets(
    transactions: list[list[str]],
    min_support: float = 0.2,
) -> tuple[pd.DataFrame, float]:
    """
    One-hot encode the transactions and run FP-Growth.

    Returns
    -------
    frequent_itemsets : DataFrame with columns ['support', 'itemsets']
    elapsed           : wall-clock seconds for mining
    """
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    df = pd.DataFrame(te_array, columns=te.columns_)

    t0 = time.perf_counter()
    frequent_itemsets = fpgrowth(df, min_support=min_support, use_colnames=True)
    elapsed = time.perf_counter() - t0

    print(f"✔  FP-Growth: {len(frequent_itemsets):,} frequent itemsets  ({elapsed:.3f}s)")
    return frequent_itemsets, elapsed


# ─────────────────────────────────────────────────────────────
# STEP 3 — CLOSED ITEMSET EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_closed_itemsets(
    frequent_itemsets: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """
    Filter frequent itemsets to keep only CLOSED ones.

    Definition
    ----------
    An itemset X is *closed* if no proper superset Y exists with
    support(Y) == support(X).  Closed itemsets are the lossless,
    non-redundant summary of all frequent itemsets.

    Algorithm
    ---------
    Sort by descending size. For each candidate, check whether any
    already-accepted closed itemset is a superset with identical support.
    If yes → redundant; skip it. Otherwise → accept as closed.

    Returns
    -------
    closed_df : DataFrame (same schema as frequent_itemsets)
    elapsed   : wall-clock seconds
    """
    t0 = time.perf_counter()

    # Work largest-first so we can prune smaller redundant subsets quickly
    df = frequent_itemsets.copy()
    df["_size"] = df["itemsets"].apply(len)
    df = df.sort_values("_size", ascending=False).reset_index(drop=True)

    closed_rows: list[dict] = []

    for _, row in df.iterrows():
        X = row["itemsets"]
        sup_X = row["support"]
        is_closed = True

        for c in closed_rows:
            Y = c["itemsets"]
            sup_Y = c["support"]
            # X is a subset of Y and has the same support → X is not closed
            if X <= Y and abs(sup_X - sup_Y) < 1e-9:
                is_closed = False
                break

        if is_closed:
            closed_rows.append({"support": sup_X, "itemsets": X})

    closed_df = pd.DataFrame(closed_rows).reset_index(drop=True)
    elapsed = time.perf_counter() - t0

    print(f"✔  Closed itemsets: {len(closed_df):,}  ({elapsed:.3f}s)")
    return closed_df, elapsed


def compute_metrics(
    frequent_itemsets: pd.DataFrame,
    closed_itemsets: pd.DataFrame,
    mining_time: float,
    closure_time: float,
) -> dict:
    """Print and return the two key project metrics."""
    total   = len(frequent_itemsets)
    closed  = len(closed_itemsets)
    reduction_pct = (1 - closed / total) * 100 if total > 0 else 0

    metrics = {
        "total_frequent":    total,
        "total_closed":      closed,
        "redundancy_reduction_pct": round(reduction_pct, 2),
        "mining_time_s":     round(mining_time, 4),
        "closure_time_s":    round(closure_time, 4),
        "total_time_s":      round(mining_time + closure_time, 4),
    }

    print("\n┌─────────────────────────────────────────┐")
    print("│           KEY METRICS                   │")
    print("├─────────────────────────────────────────┤")
    print(f"│  Frequent itemsets       : {total:>8,}   │")
    print(f"│  Closed itemsets         : {closed:>8,}   │")
    print(f"│  Redundancy reduction    : {reduction_pct:>7.1f}%   │")
    print(f"│  FP-Growth time          : {mining_time:>7.3f}s   │")
    print(f"│  Closure extraction time : {closure_time:>7.3f}s   │")
    print(f"│  Total computation time  : {mining_time+closure_time:>7.3f}s   │")
    print("└─────────────────────────────────────────┘")
    return metrics


# ─────────────────────────────────────────────────────────────
# STEP 4 — ASSOCIATION RULE GENERATION
# ─────────────────────────────────────────────────────────────

def generate_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float = 0.5,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """
    Derive association rules from frequent itemsets.

    Only rules passing BOTH min_confidence and min_lift are kept.
    Sorted by confidence (descending).
    """
    if frequent_itemsets.empty:
        print("⚠  Association rule generation skipped: no frequent itemsets found.")
        return pd.DataFrame()

    try:
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )
    except KeyError as e:
        print("⚠  Could not generate rules because required subset supports are missing.")
        print(f"   Details: {e}")
        return pd.DataFrame()

    rules = rules[rules["lift"] >= min_lift]
    rules = rules.sort_values("confidence", ascending=False).reset_index(drop=True)
    print(f"✔  Association rules: {len(rules):,}  "
          f"(min_conf={min_confidence}, min_lift={min_lift})")
    return rules


# ─────────────────────────────────────────────────────────────
# STEP 5 — RECOMMENDATION ENGINE
# ─────────────────────────────────────────────────────────────

class ArtistRecommender:
    """
    Pattern-based artist recommender.

    Scoring
    -------
    For each matching rule  antecedents ⊆ liked_artists:
        score(consequent) += confidence × lift

    The confidence × lift product rewards rules that are both
    accurate AND statistically significant.
    """

    def __init__(self, rules: pd.DataFrame, closed_itemsets: pd.DataFrame):
        self.rules = rules
        self.closed_itemsets = closed_itemsets

    # ----------------------------------------------------------
    def recommend(self, liked_artists: list[str], top_n: int = 5) -> list[tuple[str, float]]:
        """
        Parameters
        ----------
        liked_artists : artists already in the user's playlist
        top_n         : maximum number of suggestions to return

        Returns
        -------
        List of (artist_name, score) tuples, sorted by score desc.
        """
        liked_set = set(liked_artists)
        scores: dict[str, float] = defaultdict(float)

        for _, rule in self.rules.iterrows():
            antecedents = set(rule["antecedents"])
            consequents = set(rule["consequents"])

            if antecedents <= liked_set:                     # rule fires
                new_artists = consequents - liked_set        # exclude known
                for artist in new_artists:
                    scores[artist] += rule["confidence"] * rule["lift"]

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]

    # ----------------------------------------------------------
    def explain(self, liked_artists: list[str], target_artist: str) -> list[dict]:
        """
        Return every rule that contributes to recommending target_artist,
        given the user's liked list.
        """
        liked_set = set(liked_artists)
        explanations = []

        for _, rule in self.rules.iterrows():
            antecedents = set(rule["antecedents"])
            consequents = set(rule["consequents"])
            if antecedents <= liked_set and target_artist in consequents:
                explanations.append({
                    "because_you_like": sorted(antecedents),
                    "confidence":       f"{rule['confidence'] * 100:.1f}%",
                    "lift":             f"{rule['lift']:.2f}",
                    "support":          f"{rule['support']:.3f}",
                })

        return explanations


def build_demo_cases_from_rules(
    rules: pd.DataFrame,
    n_cases: int = 3,
    max_artists_per_case: int = 3,
) -> list[list[str]]:
    """
    Build demo "liked artist" inputs from strong mined rules.

    This keeps recommendation examples meaningful on real MPD subsets,
    where fixed handcrafted artists may not be frequent enough.
    """
    cases: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    for _, rule in rules.iterrows():
        ants = sorted(rule["antecedents"])
        if not ants:
            continue
        case = ants[:max_artists_per_case]
        key = tuple(case)
        if key in seen:
            continue

        seen.add(key)
        cases.append(case)
        if len(cases) >= n_cases:
            break

    return cases


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("   Spotify Playlist Pattern Miner — Closed Itemsets")
    print("   Team: DataMiners")
    print("=" * 60)

    # ── Config ────────────────────────────────────────────────
    DATA_DIR        = "./data"   # ← path to your MPD JSON folder
    MAX_PLAYLISTS   = 50_000     # ← reduce for faster testing
    MIN_SUPPORT     = 0.02       # ← for real MPD data, 0.01–0.05 is usually better
    MIN_CONFIDENCE  = 0.5
    MIN_LIFT        = 1.0
    # ──────────────────────────────────────────────────────────

    # 1. Load data
    print("\n[1/5] Loading data …")
    transactions = load_spotify_dataset(DATA_DIR, MAX_PLAYLISTS)
    print(f"      Playlists : {len(transactions):,}")

    if not transactions:
        print("\n⚠  No playlists were loaded.")
        print("   Check DATA_DIR and ensure it contains MPD JSON slice files.")
        return

    # 2. Mine frequent itemsets
    print("\n[2/5] Mining frequent itemsets with FP-Growth …")
    frequent_itemsets, mining_time = mine_frequent_itemsets(
        transactions, min_support=MIN_SUPPORT
    )

    if frequent_itemsets.empty:
        print("\n⚠  No frequent itemsets found.")
        print("   Try lowering MIN_SUPPORT (e.g., 0.01 or 0.005 for large real data).")
        return

    # 3. Extract closed itemsets
    print("\n[3/5] Extracting closed itemsets …")
    closed_itemsets, closure_time = extract_closed_itemsets(frequent_itemsets)

    if closed_itemsets.empty:
        print("\n⚠  No closed itemsets found after closure filtering.")
        print("   Try lowering MIN_SUPPORT to mine more candidate patterns.")
        return

    # Metrics
    print("\n[Metrics]")
    metrics = compute_metrics(frequent_itemsets, closed_itemsets, mining_time, closure_time)

    # 4. Generate rules
    print("\n[4/5] Generating association rules …")
    rules = generate_rules(frequent_itemsets, MIN_CONFIDENCE, MIN_LIFT)

    if rules.empty:
        print("\n⚠  No rules generated — try lowering MIN_SUPPORT or MIN_CONFIDENCE.")
        return

    print("\nTop 5 rules:")
    for _, r in rules.head(5).iterrows():
        print(f"   {set(r['antecedents'])}  →  {set(r['consequents'])}"
              f"   conf={r['confidence']:.2f}  lift={r['lift']:.2f}")

    # 5. Recommend
    print("\n[5/5] Artist recommendations …")
    recommender = ArtistRecommender(rules, closed_itemsets)

    test_cases = build_demo_cases_from_rules(rules, n_cases=3, max_artists_per_case=3)
    if test_cases:
        print("      Using rule-derived demo inputs from real data.")
    else:
        print("      Could not build demo inputs from rules; using fallback examples.")
        test_cases = [["Drake"], ["Kanye West"], ["Future"]]

    for liked in test_cases:
        print(f"\n  You like → {liked}")
        recs = recommender.recommend(liked, top_n=3)
        if not recs:
            print("    (no recommendations — try lowering MIN_SUPPORT)")
            continue
        for artist, score in recs:
            print(f"    ✦ {artist:<25}  score={score:.3f}")
        # Explain the top recommendation
        top_artist = recs[0][0]
        explanations = recommender.explain(liked, top_artist)
        if explanations:
            e = explanations[0]
            print(f"    Why {top_artist}?  "
                  f"Fans of {e['because_you_like']} also like them  "
                  f"(confidence {e['confidence']}, lift {e['lift']})")

    print("\n✅  Pipeline complete!\n")
    return metrics, rules, recommender


if __name__ == "__main__":
    main()
