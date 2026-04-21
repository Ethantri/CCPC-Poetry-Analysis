"""
GMM clustering of CCPC poems by per-line sentiment profile.

k = 16 is fixed because 4 lines × 2 states = 2⁴ possible sentiment arcs,
making 16 the natural, exhaustive taxonomy for quatrain sentiment patterns.
Each cluster is annotated with its nearest binary archetype in 起承转合 notation.

Outputs
-------
ccpc_clusters.json          – { "<title>|||<author>": cluster_id, ... }
ccpc_cluster_contents.json  – { cluster_id: { "archetype", "poems": [...] } }
figures/cluster_heatmap.png – mean P(Positive) per line, per cluster
figures/pca_scatter.png     – 2D PCA projection of all poem sentiment features
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from sklearn.mixture import GaussianMixture

# CJK font so Chinese labels render correctly in the heatmap
_CJK_CANDIDATES = ["PingFang SC", "PingFang HK", "STHeiti", "Heiti SC",
                   "Arial Unicode MS", "Noto Sans CJK SC"]
_available = {f.name for f in fm.fontManager.ttflist}
_cjk_font  = next((f for f in _CJK_CANDIDATES if f in _available), None)
if _cjk_font:
    plt.rcParams["font.family"] = _cjk_font

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SENTIMENT_MAP_PATH    = Path("data/ccpc_sentiment_map.json")
CLUSTERS_PATH         = Path("data/ccpc_clusters.json")
CLUSTER_CONTENTS_PATH = Path("data/ccpc_cluster_contents.json")
FIGURES_DIR           = Path("figures")

K           = 16    # 2⁴ binary sentiment patterns for 4 lines
RANDOM_SEED = 42

# 起承转合 position labels for the 4 lines
POSITIONS = ["起", "承", "转", "合"]

# ---------------------------------------------------------------------------
# Shared figure style  (kept in sync with analysis.py)
# ---------------------------------------------------------------------------
ROW_H    = 0.52   # inches per cluster row
TITLE_FS = 11     # figure title
TICK_FS  = 9      # axis tick labels
CELL_FS  = 8      # in-cell annotation text
CBAR_SHR = 0.6    # colorbar shrink


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_sentiment_map(path: Path) -> dict:
    """Load ccpc_sentiment_map.json → { "<title>|||<author>": [{label, score}×4] }."""
    print(f"Loading: {path}")
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"  {len(data):,} poems")
    return data


def save_json(obj, path: Path, label: str) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    print(f"Saved {label} → {path}")


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def positivity_score(entry: dict) -> float:
    """
    P(Positive) for one sentiment dict.
    The model scores the predicted class, so:
      Positive, score s  →  s
      Negative, score s  →  1 − s
    """
    return entry["score"] if entry["label"] == "Positive" else 1.0 - entry["score"]


def encode_features(sentiment_map: dict) -> tuple[list[str], np.ndarray]:
    """
    Returns
    -------
    keys     : list of "<title>|||<author>" strings
    features : float32 array (n_poems, n_lines)
    """
    keys, rows = [], []
    for key, line_sentiments in sentiment_map.items():
        keys.append(key)
        rows.append([positivity_score(s) for s in line_sentiments])
    features = np.array(rows, dtype=np.float32)
    print(f"Feature matrix: {features.shape}  (poems × lines)")
    return keys, features


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def fit_gmm(features: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a GMM with exactly k components.

    Returns
    -------
    labels    : int array (n_poems,) with cluster assignments 0..k-1
    centroids : float array (k, n_lines) — mean feature vector per cluster
    """
    print(f"\nFitting GMM (k={k}) …")
    gmm    = GaussianMixture(n_components=k, covariance_type="full",
                             random_state=seed, n_init=5)
    gmm.fit(features)
    labels = gmm.predict(features)

    centroids = np.array([features[labels == c].mean(axis=0) for c in range(k)])
    return labels, centroids


def renumber_clusters(
    labels: np.ndarray, centroids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reassign cluster IDs so C0 = highest mean positivity, C1 = next, …, C15 = lowest.

    The GMM assigns IDs arbitrarily (e.g. the most-positive cluster might come
    out as cluster 8).  Renumbering here means every downstream file and figure
    uses IDs that are already in the natural display order, so no sorting is
    needed later.
    """
    order  = np.argsort(centroids.mean(axis=1))[::-1]   # descending positivity
    remap  = {int(old): new for new, old in enumerate(order)}
    new_labels    = np.array([remap[int(l)] for l in labels])
    new_centroids = centroids[order]
    return new_labels, new_centroids


# ---------------------------------------------------------------------------
# Archetype annotation
# ---------------------------------------------------------------------------

def archetype_label(centroid: np.ndarray) -> str:
    """
    Nearest binary sentiment arc for a cluster centroid, in 起承转合 notation.
    Each position thresholded at 0.5: ≥ 0.5 → '+', < 0.5 → '−'.

    Example: [0.41, 0.58, 0.06, 0.52]  →  '起− 承+ 转− 合+'
    """
    return "  ".join(
        f"{pos}{'＋' if v >= 0.5 else '－'}"
        for pos, v in zip(POSITIONS, centroid)
    )


def archetype_purity(centroid: np.ndarray) -> float:
    """
    Distance from the centroid to its nearest binary corner in [0,1]^n.
    0.0 = perfectly pure, 0.5 = maximally ambiguous on every line.
    """
    nearest_corner = (centroid >= 0.5).astype(float)
    return float(np.linalg.norm(centroid - nearest_corner))


def annotate_archetypes(centroids: np.ndarray) -> list[dict]:
    """
    Return a list of archetype dicts (one per cluster), sorted by cluster id.
    Each dict has: archetype (str), purity (float), centroid (list).
    """
    return [
        {
            "archetype": archetype_label(centroids[c]),
            "purity":    round(archetype_purity(centroids[c]), 4),
            "centroid":  {f"line_{i+1}": round(float(v), 4)
                          for i, v in enumerate(centroids[c])},
        }
        for c in range(len(centroids))
    ]


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_cluster_heatmap(
    features: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    out_dir: Path,
) -> None:
    """
    Heatmap of mean P(Positive) per line per cluster.
    Y-axis shows cluster id + its nearest binary archetype in 起承转合 notation.
    Rows sorted by descending overall positivity.
    """
    k       = len(centroids)
    n_lines = features.shape[1]

    # IDs are already in descending-positivity order after renumber_clusters()
    row_labels = [f"C{c}" for c in range(k)]
    mat        = centroids

    fig, ax = plt.subplots(figsize=(7, k * ROW_H + 2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(n_lines))
    ax.set_xticklabels([f"Line {i+1}\n({POSITIONS[i]})" for i in range(n_lines)],
                       fontsize=TICK_FS)
    ax.set_yticks(range(k))
    ax.set_yticklabels(row_labels, fontsize=TICK_FS)
    ax.set_title(
        f"Mean P(Positive) per line — GMM k={k}\n"
        "Green = positive  ·  Red = negative",
        fontsize=TITLE_FS,
    )
    for r, row in enumerate(mat):
        for col, val in enumerate(row):
            ax.text(col, r, f"{val:.2f}", ha="center", va="center",
                    fontsize=CELL_FS, color="black")

    plt.colorbar(im, ax=ax, label="Mean P(Positive)", shrink=CBAR_SHR)
    plt.tight_layout()
    out_path = out_dir / "cluster_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved heatmap → {out_path}")


def plot_pca_scatter(
    features: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    out_dir: Path,
) -> None:
    """
    2D PCA projection of all poem sentiment features, colored by cluster.

    Shows how well the 16 GMM clusters partition the 4D sentiment space.
    Individual poems are plotted as semi-transparent micro-dots (so density
    is visible without over-plotting); cluster centroids are overlaid as bold
    markers with labels.

    PC1 typically captures overall positivity; PC2 captures the largest
    remaining contrast (often 转 vs other lines).
    """
    from sklearn.decomposition import PCA

    pca    = PCA(n_components=2, random_state=RANDOM_SEED)
    proj   = pca.fit_transform(features)      # (n_poems, 2)
    c_proj = pca.transform(centroids)         # (K, 2)
    var    = pca.explained_variance_ratio_

    k    = len(centroids)
    cmap = plt.colormaps.get_cmap("tab20").resampled(k)

    fig, ax = plt.subplots(figsize=(8, 6.5))

    # Individual poems — tiny, semi-transparent, rasterized for speed
    for c in range(k):
        mask = labels == c
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   color=cmap(c), alpha=0.06, s=1, linewidths=0,
                   rasterized=True)

    # Centroids — large, edged, labeled
    for c in range(k):
        ax.scatter(c_proj[c, 0], c_proj[c, 1],
                   color=cmap(c), s=140, edgecolors="black",
                   linewidths=0.7, zorder=5)
        ax.text(c_proj[c, 0], c_proj[c, 1],
                f" C{c}", fontsize=7.5, fontweight="bold",
                va="center", zorder=6)

    ax.set_xlabel(f"PC1  ({var[0]*100:.1f}% var explained)", fontsize=TICK_FS)
    ax.set_ylabel(f"PC2  ({var[1]*100:.1f}% var explained)", fontsize=TICK_FS)
    ax.set_title(
        f"PCA projection of poem sentiment profiles  (GMM k={k})\n"
        "Each point = one poem  ·  Large markers = cluster centroids",
        fontsize=TITLE_FS,
    )
    plt.tight_layout()

    out_path = out_dir / "pca_scatter.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved PCA scatter → {out_path}")


# ---------------------------------------------------------------------------
# Result assembly
# ---------------------------------------------------------------------------

def build_cluster_map(keys: list[str], labels: np.ndarray,
                      archetypes: list[dict]) -> dict:
    """{ "<title>|||<author>": { "cluster_id": int, "archetype": str } }"""
    return {
        key: {
            "cluster_id": int(lbl),
            "archetype":  archetypes[int(lbl)]["archetype"],
        }
        for key, lbl in zip(keys, labels)
    }


def build_cluster_contents(keys: list[str], labels: np.ndarray,
                           archetypes: list[dict]) -> dict:
    """
    { "cluster_id": { "archetype": str, "purity": float,
                       "centroid": {...}, "poems": [...] } }
    """
    contents: dict[str, dict] = {}
    for key, lbl in zip(keys, labels):
        sid = str(int(lbl))
        if sid not in contents:
            contents[sid] = {**archetypes[int(lbl)], "poems": []}
        contents[sid]["poems"].append(key)
    return contents


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    CLUSTERS_PATH.parent.mkdir(exist_ok=True)
    np.random.seed(RANDOM_SEED)

    sentiment_map      = load_sentiment_map(SENTIMENT_MAP_PATH)
    keys, features     = encode_features(sentiment_map)
    labels, centroids  = fit_gmm(features, K, RANDOM_SEED)
    labels, centroids  = renumber_clusters(labels, centroids)
    archetypes         = annotate_archetypes(centroids)

    for c in range(K):
        print(f"  cluster {c:>2}: {(labels == c).sum():,} poems")

    plot_cluster_heatmap(features, labels, centroids, FIGURES_DIR)
    plot_pca_scatter(features, labels, centroids, FIGURES_DIR)

    cluster_map      = build_cluster_map(keys, labels, archetypes)
    cluster_contents = build_cluster_contents(keys, labels, archetypes)

    save_json(cluster_map,      CLUSTERS_PATH,         "cluster map (poem → id + archetype)")
    save_json(cluster_contents, CLUSTER_CONTENTS_PATH, "cluster contents (id → poems)")

    # Summary table
    n_lines = features.shape[1]
    header  = "  ".join(f"{'Line'+str(i+1):>6}" for i in range(n_lines))
    print(f"\n--- Cluster summary (k={K}) ---")
    print(f"{'C':>3}  {'Archetype':<28}  {'Purity':>6}  {'Size':>8}  {header}")
    print("-" * (52 + 9 * n_lines))
    for c in range(K):
        mask = labels == c
        vals = "  ".join(f"{v:.3f}" for v in centroids[c])
        arch = archetypes[c]
        print(f"{c:>3}  {arch['archetype']:<28}  {arch['purity']:>6.3f}"
              f"  {mask.sum():>8,}  {vals}")


if __name__ == "__main__":
    main()
