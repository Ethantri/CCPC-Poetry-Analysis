"""
Dynasty, author, and topic representation analysis per sentiment cluster.

For each GMM cluster, computes:
  - raw dynasty/author/topic counts
  - cluster-internal proportions
  - Pearson standardised residuals vs. the corpus baseline

Outputs
-------
figures/sentiment_arcs.png   – sentiment arc line chart per cluster
figures/cluster_summary.png  – four-panel summary: sentiment · dynasty · topic · authors
data/dynasty_analysis.json   – full per-cluster dynasty statistics
data/author_analysis.json    – full per-cluster author statistics (top N only)
data/topic_analysis.json     – full per-cluster topic statistics
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from collections import Counter
from pathlib import Path

# CJK font for axis labels
_CJK_CANDIDATES = ["PingFang SC", "PingFang HK", "STHeiti", "Heiti SC",
                   "Arial Unicode MS", "Noto Sans CJK SC"]
_available = {f.name for f in fm.fontManager.ttflist}
_cjk_font  = next((f for f in _CJK_CANDIDATES if f in _available), None)
if _cjk_font:
    plt.rcParams["font.family"] = _cjk_font

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CCPC_PATH             = Path("CCPC/ccpc_train_v1.0.json")
CLUSTER_CONTENTS_PATH = Path("data/ccpc_cluster_contents.json")
OUTPUT_JSON           = Path("data/dynasty_analysis.json")
AUTHOR_OUTPUT_JSON    = Path("data/author_analysis.json")
TOPIC_OUTPUT_JSON     = Path("data/topic_analysis.json")
FIGURES_DIR           = Path("figures")

# Dynasties to show individually; all others → "Other"
MAJOR_DYNASTIES = ["Song", "Ming", "Tang", "Yuan", "Jin"]

# Top-N authors to include in the author heatmap.
# Authors need enough poems for reliable Pearson residuals:
# with TOP_N_AUTHORS=30, the smallest included author has ~385 poems
# → expected ~24 poems/cluster → sqrt(E) ≈ 5 → residuals are meaningful.
TOP_N_AUTHORS = 30

# Colour palette (one per major dynasty + Other)
DYNASTY_COLOURS = {
    "Song":  "#4C72B0",
    "Ming":  "#DD8452",
    "Tang":  "#55A868",
    "Yuan":  "#C44E52",
    "Jin":   "#8172B2",
    "Other": "#BAB0AC",
}

# Topic keywords — a poem matches a topic if any keyword appears in its text
# (title + content + keywords field).  Multi-matching is allowed.
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "season":           ["春", "秋"],
    "nature":           ["月", "山", "水", "花"],
    "travel / exile":   ["行", "旅", "客"],
    "farewell":         ["送", "别"],
    "war / frontier":   ["塞", "军", "战"],
    "memory / longing": ["忆", "怀", "思"],
    "palace / solitude":["宫", "闺", "愁", "独"],
}
TOPICS = list(TOPIC_KEYWORDS.keys())

SUMMARY_N_AUTH = 8   # authors shown in the summary figure


# ---------------------------------------------------------------------------
# Shared figure style  (kept in sync with clustering.py)
# ---------------------------------------------------------------------------
ROW_H    = 0.52   # inches per cluster row  → same as cluster_heatmap
COL_W    = 0.46   # inches per author column (author heatmap only)
TITLE_FS = 11     # figure title
TICK_FS  = 9      # axis tick labels
CELL_FS  = 8      # in-cell annotation text
CBAR_SHR = 0.6    # colorbar shrink


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_ccpc(
    path: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """
    Build three lookups keyed by "<title>|||<author>":
      dynasty_lookup : key → dynasty (title-cased, normalised)
      author_lookup  : key → author
      content_lookup : key → searchable text (title + lines + keywords)
    """
    dynasty_lookup, author_lookup, content_lookup = {}, {}, {}
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            poem    = json.loads(raw)
            key     = f"{poem['title']}|||{poem['author']}"
            dynasty_lookup[key] = poem["dynasty"].strip().title()
            author_lookup[key]  = poem["author"].strip()
            # Concatenate every text field for keyword matching
            kws  = poem.get("keywords", [])
            text = (poem.get("title", "") + " "
                    + poem.get("content", "").replace("|", " ") + " "
                    + " ".join(kws if isinstance(kws, list) else [kws]))
            content_lookup[key] = text
    print(f"Loaded {len(dynasty_lookup):,} poems from {path}")
    return dynasty_lookup, author_lookup, content_lookup


def load_cluster_contents(path: Path) -> dict[str, list[str]]:
    """Load ccpc_cluster_contents.json → { "cluster_id": { "poems": [...] } }."""
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"Loaded {len(data)} clusters from {path}")
    return data


def save_json(obj, path: Path, label: str) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    print(f"Saved {label} → {path}")


def canonical_cluster_order(cluster_contents: dict) -> list[int]:
    """
    Return cluster IDs in ascending numeric order.

    After clustering.py renumbers clusters by descending mean positivity,
    C0 is already the most positive cluster and C15 the least, so numeric
    order is the correct display order everywhere.
    """
    return sorted(int(cid) for cid in cluster_contents.keys())


# ---------------------------------------------------------------------------
# Dynasty normalisation
# ---------------------------------------------------------------------------

def normalise_dynasty(raw: str) -> str:
    """Collapse minor dynasties into 'Other'; keep the five major ones."""
    return raw if raw in MAJOR_DYNASTIES else "Other"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def corpus_baseline(dynasty_lookup: dict[str, str]) -> dict[str, float]:
    """Fraction of the full corpus belonging to each (normalised) dynasty."""
    counts = Counter(normalise_dynasty(d) for d in dynasty_lookup.values())
    total  = sum(counts.values())
    return {d: counts[d] / total for d in MAJOR_DYNASTIES + ["Other"]}


def cluster_dynasty_stats(
    cluster_contents: dict,
    dynasty_lookup: dict[str, str],
    baseline: dict[str, float],
) -> list[dict]:
    """
    For each cluster, compute per-dynasty counts, proportions, and
    over-representation ratio vs. the corpus baseline.

    over_rep[dynasty] = (cluster_proportion / corpus_proportion)
      > 1  →  dynasty is more common in this cluster than in the corpus
      < 1  →  under-represented
    """
    results = []
    dynasties = MAJOR_DYNASTIES + ["Other"]

    for cid, entry in sorted(cluster_contents.items(), key=lambda x: int(x[0])):
        poems  = entry["poems"]
        counts = Counter(
            normalise_dynasty(dynasty_lookup.get(p, "Other"))
            for p in poems
        )
        total = len(poems)
        props    = {d: counts[d] / total          for d in dynasties}
        over_rep = {d: (props[d] / baseline[d]) if baseline[d] > 0 else 0
                    for d in dynasties}

        results.append({
            "cluster_id":       int(cid),
            "archetype":        entry.get("archetype", ""),
            "size":             total,
            "dynasty_counts":   {d: counts[d]   for d in dynasties},
            "dynasty_props":    {d: round(props[d], 4)    for d in dynasties},
            "over_rep":         {d: round(over_rep[d], 4) for d in dynasties},
            "dominant_dynasty": max(props, key=props.get),
        })

    return results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_stacked_bar(stats: list[dict], baseline: dict[str, float],
                     cluster_order: list[int], out_dir: Path) -> None:
    """
    Stacked bar chart: dynasty share per cluster.
    Clusters ordered by descending mean positivity (canonical order).
    """
    dynasties = MAJOR_DYNASTIES + ["Other"]

    # Re-index stats by cluster_id so we can apply canonical order
    stats_by_id = {s["cluster_id"]: s for s in stats}
    ordered     = [stats_by_id[cid] for cid in cluster_order]

    x       = np.arange(len(ordered))
    xlabels = [f"C{s['cluster_id']}" for s in ordered]

    fig, ax = plt.subplots(figsize=(14, 5))
    bottoms = np.zeros(len(ordered))

    for dynasty in dynasties:
        vals = np.array([s["dynasty_props"][dynasty] for s in ordered])
        ax.bar(x, vals, bottom=bottoms, label=dynasty,
               color=DYNASTY_COLOURS[dynasty], edgecolor="white", linewidth=0.4)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=TICK_FS)
    ax.set_ylabel("Proportion of cluster")
    ax.set_ylim(0, 1)
    ax.set_title("Dynasty representation per cluster\n"
                 "(ordered by descending mean positivity)", fontsize=TITLE_FS)
    ax.legend(loc="upper right", fontsize=9, ncol=3)
    plt.tight_layout()

    out_path = out_dir / "dynasty_proportions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved stacked bar → {out_path}")


def plot_overrep_heatmap(stats: list[dict], baseline: dict[str, float],
                         cluster_order: list[int], out_dir: Path) -> None:
    """
    Heatmap of Pearson standardised residuals per dynasty per cluster.

    Rows (clusters) follow the same canonical order as cluster_heatmap.png
    (descending mean positivity) so cross-figure comparison is straightforward.

        r[c, d] = (observed[c,d] - expected[c,d]) / sqrt(expected[c,d])

    |r| > 2 ≈ meaningful deviation (~95% threshold).
    "Other" excluded: near-zero expected counts make residuals unstable.
    """
    dynasties  = MAJOR_DYNASTIES   # drop "Other"
    stats_by_id = {s["cluster_id"]: s for s in stats}
    ordered    = [stats_by_id[cid] for cid in cluster_order]
    cids       = [f"C{cid}" for cid in cluster_order]

    mat = np.array([
        [
            (s["dynasty_counts"][d] - s["size"] * baseline[d])
            / np.sqrt(max(s["size"] * baseline[d], 1e-6))
            for d in dynasties
        ]
        for s in ordered
    ])  # shape: (n_clusters, n_dynasties)

    k    = len(cluster_order)
    vmax = min(np.abs(mat).max(), 5.0)

    fig, ax = plt.subplots(figsize=(7, k * ROW_H + 2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(dynasties)))
    ax.set_xticklabels(dynasties, fontsize=TICK_FS)
    ax.set_yticks(range(k))
    ax.set_yticklabels(cids, fontsize=TICK_FS)
    ax.set_title(
        "Dynasty over/under-representation per cluster\n"
        "Pearson residual  ·  green = over, red = under  ·  |r| > 2 ≈ meaningful",
        fontsize=TITLE_FS,
    )

    for r in range(k):
        for col in range(len(dynasties)):
            ax.text(col, r, f"{mat[r, col]:+.1f}",
                    ha="center", va="center", fontsize=CELL_FS, color="black")

    plt.colorbar(im, ax=ax, label="Pearson residual  (σ from expected)",
                 shrink=CBAR_SHR)
    plt.tight_layout()

    out_path = out_dir / "dynasty_overrep.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved over-rep heatmap → {out_path}")


# ---------------------------------------------------------------------------
# Author analysis
# ---------------------------------------------------------------------------

def top_authors(dynasty_lookup: dict[str, str],
                poem_to_author: dict[str, str],
                n: int) -> list[str]:
    """Return the n most prolific authors in the corpus."""
    counts = Counter(poem_to_author.values())
    return [author for author, _ in counts.most_common(n)]


def author_baseline(poem_to_author: dict[str, str],
                    authors: list[str]) -> dict[str, float]:
    """Corpus-wide fraction of poems belonging to each top author."""
    total  = len(poem_to_author)
    counts = Counter(poem_to_author.values())
    return {a: counts[a] / total for a in authors}


def cluster_author_stats(
    cluster_contents: dict,
    poem_to_author: dict[str, str],
    authors: list[str],
    baseline: dict[str, float],
) -> list[dict]:
    """
    For each cluster, compute per-author counts, proportions, and
    Pearson residuals for the top-N authors.
    """
    results = []
    for cid, entry in sorted(cluster_contents.items(), key=lambda x: int(x[0])):
        poems  = entry["poems"]
        counts = Counter(poem_to_author.get(p, "") for p in poems)
        total  = len(poems)

        author_counts = {a: counts[a] for a in authors}
        author_props  = {a: counts[a] / total for a in authors}
        residuals     = {
            a: (counts[a] - total * baseline[a]) / max(np.sqrt(total * baseline[a]), 1e-6)
            for a in authors
        }
        results.append({
            "cluster_id":     int(cid),
            "size":           total,
            "author_counts":  author_counts,
            "author_props":   {a: round(v, 5) for a, v in author_props.items()},
            "residuals":      {a: round(v, 3) for a, v in residuals.items()},
            "top_author":     max(residuals, key=residuals.get),
        })
    return results


def plot_author_heatmap(
    author_stats: list[dict],
    authors: list[str],
    cluster_order: list[int],
    out_dir: Path,
) -> None:
    """
    Pearson residual heatmap: rows = clusters (canonical order), cols = authors.

    Cluster rows follow the same descending-positivity order as
    cluster_heatmap.png and dynasty_overrep.png.
    Authors are sorted by descending max |residual| (most distinctive first).
    Only cells with |r| ≥ 2 are annotated to keep the denser grid legible.
    """
    stats_by_id = {s["cluster_id"]: s for s in author_stats}
    k           = len(cluster_order)

    # Matrix: (n_clusters, n_authors), rows in canonical order
    mat = np.array([
        [stats_by_id[cid]["residuals"][a] for a in authors]
        for cid in cluster_order
    ])  # shape: (k, n_authors)

    # Sort authors by descending max |residual| so most distinctive appear first
    col_order      = np.argsort(np.abs(mat).max(axis=0))[::-1]
    mat            = mat[:, col_order]
    authors_sorted = [authors[i] for i in col_order]

    cids = [f"C{cid}" for cid in cluster_order]
    vmax = min(np.abs(mat).max(), 8.0)

    fig, ax = plt.subplots(figsize=(len(authors_sorted) * COL_W + 2, k * ROW_H + 2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(authors_sorted)))
    ax.set_xticklabels(authors_sorted, fontsize=TICK_FS, rotation=45, ha="right")
    ax.set_yticks(range(k))
    ax.set_yticklabels(cids, fontsize=TICK_FS)
    ax.set_title(
        f"Author over/under-representation per cluster  (top {len(authors)} authors)\n"
        "Pearson residual  ·  green = over, red = under  ·  |r| > 2 ≈ meaningful",
        fontsize=TITLE_FS,
    )

    for r in range(k):
        for col in range(len(authors_sorted)):
            val = mat[r, col]
            if abs(val) >= 2.0:
                ax.text(col, r, f"{val:+.1f}",
                        ha="center", va="center", fontsize=CELL_FS,
                        color="black", fontweight="bold")

    plt.colorbar(im, ax=ax, label="Pearson residual  (σ from expected)",
                 shrink=CBAR_SHR)
    plt.tight_layout()

    out_path = out_dir / "author_overrep.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved author heatmap → {out_path}")


# ---------------------------------------------------------------------------
# Topic analysis
# ---------------------------------------------------------------------------

def detect_topics(text: str) -> list[str]:
    """Return every topic whose keywords appear at least once in text."""
    return [t for t, kws in TOPIC_KEYWORDS.items() if any(kw in text for kw in kws)]


def topic_baseline(content_lookup: dict[str, str]) -> dict[str, float]:
    """
    Corpus-wide fraction of poems that match each topic.

    A poem can match multiple topics, so fractions need not sum to 1.
    The baseline is used as the expected proportion inside each cluster under
    the null hypothesis that topic and cluster are independent.
    """
    total  = len(content_lookup)
    counts = {t: 0 for t in TOPICS}
    for text in content_lookup.values():
        for t in detect_topics(text):
            counts[t] += 1
    return {t: counts[t] / total for t in TOPICS}


def cluster_topic_stats(
    cluster_contents: dict,
    content_lookup: dict[str, str],
    baseline: dict[str, float],
) -> list[dict]:
    """
    For each cluster, compute per-topic counts, proportions, and
    Pearson standardised residuals vs. the corpus baseline.
    """
    results = []
    for cid, entry in sorted(cluster_contents.items(), key=lambda x: int(x[0])):
        poems  = entry["poems"]
        total  = len(poems)
        counts = {t: 0 for t in TOPICS}
        for key in poems:
            for t in detect_topics(content_lookup.get(key, "")):
                counts[t] += 1
        props     = {t: counts[t] / total for t in TOPICS}
        residuals = {
            t: (counts[t] - total * baseline[t])
               / max(np.sqrt(total * baseline[t]), 1e-6)
            for t in TOPICS
        }
        results.append({
            "cluster_id":   int(cid),
            "size":         total,
            "topic_counts": counts,
            "topic_props":  {t: round(v, 4) for t, v in props.items()},
            "residuals":    {t: round(v, 3) for t, v in residuals.items()},
            "top_topic":    max(residuals, key=residuals.get),
        })
    return results


def plot_topic_heatmap(
    topic_stats: list[dict],
    cluster_order: list[int],
    out_dir: Path,
) -> None:
    """
    Pearson residual heatmap: rows = clusters (canonical order), cols = topics.
    All cells annotated (7 topics × 16 clusters = 112 cells, easily legible).
    """
    stats_by_id = {s["cluster_id"]: s for s in topic_stats}
    ordered     = [stats_by_id[cid] for cid in cluster_order]
    cids        = [f"C{cid}" for cid in cluster_order]
    k           = len(cluster_order)

    mat = np.array([
        [s["residuals"][t] for t in TOPICS]
        for s in ordered
    ])  # shape: (k, n_topics)

    vmax = min(np.abs(mat).max(), 5.0)

    fig, ax = plt.subplots(figsize=(len(TOPICS) * 1.4 + 2, k * ROW_H + 2))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(TOPICS)))
    ax.set_xticklabels(TOPICS, fontsize=TICK_FS, rotation=25, ha="right")
    ax.set_yticks(range(k))
    ax.set_yticklabels(cids, fontsize=TICK_FS)
    ax.set_title(
        "Topic over/under-representation per cluster\n"
        "Pearson residual  ·  green = over, red = under  ·  |r| > 2 ≈ meaningful",
        fontsize=TITLE_FS,
    )

    for r in range(k):
        for col in range(len(TOPICS)):
            ax.text(col, r, f"{mat[r, col]:+.1f}",
                    ha="center", va="center", fontsize=CELL_FS, color="black")

    plt.colorbar(im, ax=ax, label="Pearson residual  (σ from expected)",
                 shrink=CBAR_SHR)
    plt.tight_layout()

    out_path = out_dir / "topic_overrep.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved topic heatmap → {out_path}")


# ---------------------------------------------------------------------------
# Summary figure
# ---------------------------------------------------------------------------

def plot_cluster_summary(
    cluster_contents: dict,
    dynasty_stats: list[dict],
    dynasty_baseline: dict[str, float],
    topic_stats: list[dict],
    author_stats: list[dict],
    authors: list[str],
    cluster_order: list[int],
    out_dir: Path,
    n_auth: int = SUMMARY_N_AUTH,
) -> None:
    """
    Four-panel figure with one row per cluster (C0 = most positive → C15 = least).

    Panel 1 — Sentiment: absolute P(Positive) per 起承转合 line.
    Panel 2 — Dynasty:   Pearson residuals for Song / Ming / Tang / Yuan / Jin.
    Panel 3 — Topic:     Pearson residuals for the seven keyword-based topics.
    Panel 4 — Authors:   Pearson residuals for the n_auth most distinctive authors.

    The y-axis (cluster labels) is shown only on the leftmost panel; all panels
    share the same row order so the eye can scan horizontally across a single
    cluster row to read its full profile.
    """
    k = len(cluster_order)

    # ── 1. Build matrices ──────────────────────────────────────────────────

    sent_mat = np.array([
        [cluster_contents[str(cid)]["centroid"][f"line_{i+1}"] for i in range(4)]
        for cid in cluster_order
    ])  # (k, 4)  absolute P(Positive)

    dyn_by_id = {s["cluster_id"]: s for s in dynasty_stats}
    dyn_mat = np.array([
        [
            (dyn_by_id[cid]["dynasty_counts"][d] - dyn_by_id[cid]["size"] * dynasty_baseline[d])
            / np.sqrt(max(dyn_by_id[cid]["size"] * dynasty_baseline[d], 1e-6))
            for d in MAJOR_DYNASTIES
        ]
        for cid in cluster_order
    ])  # (k, 5)  Pearson residuals

    top_by_id = {s["cluster_id"]: s for s in topic_stats}
    top_mat = np.array([
        [top_by_id[cid]["residuals"][t] for t in TOPICS]
        for cid in cluster_order
    ])  # (k, 7)  Pearson residuals

    ath_by_id    = {s["cluster_id"]: s for s in author_stats}
    ath_mat_full = np.array([
        [ath_by_id[cid]["residuals"][a] for a in authors]
        for cid in cluster_order
    ])  # (k, 30)  Pearson residuals — select most distinctive subset
    auth_sel  = np.argsort(np.abs(ath_mat_full).max(axis=0))[::-1][:n_auth]
    ath_mat   = ath_mat_full[:, auth_sel]
    auth_lbls = [authors[i] for i in auth_sel]

    # ── 2. Figure layout ───────────────────────────────────────────────────

    N_SENT = 4
    N_DYN  = len(MAJOR_DYNASTIES)   # 5
    N_TOP  = len(TOPICS)            # 7
    N_ATH  = n_auth                 # 8
    GAP    = 1.2                    # spacer width in column-units between Sentiment and the rest

    col_w = 0.58   # inches per data column
    fig_h = k * ROW_H + 2.6
    fig_w = (N_SENT + GAP + N_DYN + N_TOP + N_ATH) * col_w + 3.8

    fig, axes = plt.subplots(
        1, 5, figsize=(fig_w, fig_h), layout="constrained",
        gridspec_kw={"width_ratios": [N_SENT, GAP, N_DYN, N_TOP, N_ATH]},
    )
    ax_sent, ax_gap, ax_dyn, ax_top, ax_ath = axes
    ax_gap.set_visible(False)   # purely visual whitespace

    cid_labels = [f"C{cid}" for cid in cluster_order]
    res_vmax   = min(max(np.abs(dyn_mat).max(),
                         np.abs(top_mat).max(),
                         np.abs(ath_mat).max()), 6.0)

    # ── 3. Sentiment panel (absolute scale 0→1) ────────────────────────────

    im_sent = ax_sent.imshow(sent_mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax_sent.set_xticks(range(N_SENT))
    ax_sent.set_xticklabels(["起\n(L1)", "承\n(L2)", "转\n(L3)", "合\n(L4)"],
                             fontsize=TICK_FS)
    ax_sent.set_yticks(range(k))
    ax_sent.set_yticklabels(cid_labels, fontsize=TICK_FS)
    ax_sent.set_title("Sentiment\nP(Positive)", fontsize=TITLE_FS, pad=4)
    for r in range(k):
        for c in range(N_SENT):
            ax_sent.text(c, r, f"{sent_mat[r, c]:.2f}",
                         ha="center", va="center", fontsize=7, color="black")

    # ── 4. Residual panels (shared diverging scale) ────────────────────────

    im_res = None
    for ax, mat, xlabels, title in [
        (ax_dyn, dyn_mat, MAJOR_DYNASTIES,  "Dynasty\n(Pearson r)"),
        (ax_top, top_mat, TOPICS,            "Topic\n(Pearson r)"),
        (ax_ath, ath_mat, auth_lbls,         f"Top {n_auth} authors\n(Pearson r)"),
    ]:
        im_res = ax.imshow(mat, aspect="auto", cmap="RdYlGn",
                           vmin=-res_vmax, vmax=res_vmax)
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels(xlabels, fontsize=TICK_FS, rotation=35, ha="right")
        ax.set_yticks(range(k))
        ax.set_yticklabels([])
        ax.set_title(title, fontsize=TITLE_FS, pad=4)
        # Annotate only meaningful cells to avoid clutter
        for r in range(k):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if abs(val) >= 2.0:
                    ax.text(c, r, f"{val:+.1f}",
                            ha="center", va="center", fontsize=7,
                            color="black", fontweight="bold")

    # ── 5. Colorbars ───────────────────────────────────────────────────────

    fig.colorbar(im_sent, ax=ax_sent, shrink=0.55, pad=0.04,
                 label="P(Positive)")
    fig.colorbar(im_res, ax=[ax_dyn, ax_top, ax_ath], shrink=0.55, pad=0.02,
                 label="Pearson residual  (σ from expected)")

    fig.suptitle(
        "Cluster profile summary  —  sentiment · dynasty · topic · authors",
        fontsize=13,
    )

    out_path = out_dir / "cluster_summary.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cluster summary → {out_path}")


# ---------------------------------------------------------------------------
# Sentiment arc chart
# ---------------------------------------------------------------------------

def plot_sentiment_arcs(
    cluster_contents: dict,
    cluster_order: list[int],
    out_dir: Path,
) -> None:
    """
    Line chart of cluster sentiment centroids across 起 → 承 → 转 → 合.

    Each line = one cluster.  The heatmap encodes the same numbers but this
    view makes the *sequential trajectory* legible:  you can immediately see
    which clusters rise, fall, reverse mid-poem, or stay flat.

    Visual encoding:
      - Color  : mean positivity across all four lines (RdYlGn, same scale
                 as cluster_heatmap.png so colours are directly comparable).
      - Width  : cluster size — thicker lines have more poems.
      - Labels : cluster ID placed at the right edge of each line.
    """
    positions  = ["起\n(L1)", "承\n(L2)", "转\n(L3)", "合\n(L4)"]
    x          = np.arange(4)
    cmap       = plt.cm.RdYlGn

    sizes = np.array([len(cluster_contents[str(cid)]["poems"])
                      for cid in cluster_order], dtype=float)
    means = np.array([
        sum(cluster_contents[str(cid)]["centroid"].values()) / 4
        for cid in cluster_order
    ])

    lw_min, lw_max = 0.8, 4.0
    lw_range = lw_max - lw_min

    fig, ax = plt.subplots(figsize=(6.5, 5))

    for i, cid in enumerate(cluster_order):
        c       = cluster_contents[str(cid)]["centroid"]
        y       = [c[f"line_{j+1}"] for j in range(4)]
        color   = cmap(means[i])
        lw      = lw_min + lw_range * (sizes[i] / sizes.max())
        ax.plot(x, y, color=color, linewidth=lw, alpha=0.88, solid_capstyle="round")
        # Label at the right end, nudged slightly right
        ax.text(3.08, y[-1], f"C{cid}",
                fontsize=7, va="center", color=color, fontweight="bold")

    ax.axhline(0.5, color="grey", lw=0.9, ls="--", alpha=0.55, zorder=0)
    ax.text(-0.18, 0.505, "neutral", fontsize=7, color="grey", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(positions, fontsize=TICK_FS)
    ax.set_ylabel("Mean P(Positive)", fontsize=TICK_FS)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(-0.25, 3.75)
    ax.set_title(
        "Sentiment arc per cluster  (起 → 承 → 转 → 合)\n"
        "Color: overall positivity  ·  Width: cluster size",
        fontsize=TITLE_FS,
    )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Mean P(Positive)", shrink=CBAR_SHR)
    plt.tight_layout()

    out_path = out_dir / "sentiment_arcs.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved sentiment arc chart → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    OUTPUT_JSON.parent.mkdir(exist_ok=True)

    dynasty_lookup, author_lookup, content_lookup = load_ccpc(CCPC_PATH)
    cluster_contents = load_cluster_contents(CLUSTER_CONTENTS_PATH)

    # Canonical cluster order (C0 = most positive → C15 = least positive)
    cluster_order = canonical_cluster_order(cluster_contents)

    # --- Dynasty analysis ---
    baseline      = corpus_baseline(dynasty_lookup)
    print("\nCorpus baseline (dynasty):")
    for d, p in sorted(baseline.items(), key=lambda x: -x[1]):
        print(f"  {d:<8} {p*100:.1f}%")

    dynasty_stats = cluster_dynasty_stats(cluster_contents, dynasty_lookup, baseline)
    save_json(dynasty_stats, OUTPUT_JSON, "dynasty analysis")

    # --- Author analysis ---
    authors       = top_authors(dynasty_lookup, author_lookup, TOP_N_AUTHORS)
    auth_baseline = author_baseline(author_lookup, authors)
    print(f"\nTop {TOP_N_AUTHORS} authors (corpus share):")
    for a in authors:
        print(f"  {a:<12} {auth_baseline[a]*100:.2f}%")

    author_stats = cluster_author_stats(
        cluster_contents, author_lookup, authors, auth_baseline
    )
    save_json(author_stats, AUTHOR_OUTPUT_JSON, "author analysis")

    # --- Topic analysis ---
    t_baseline = topic_baseline(content_lookup)
    print("\nCorpus baseline (topic):")
    for t, p in t_baseline.items():
        print(f"  {t:<22} {p*100:.1f}%")

    topic_stats = cluster_topic_stats(cluster_contents, content_lookup, t_baseline)
    save_json(topic_stats, TOPIC_OUTPUT_JSON, "topic analysis")

    # --- Sentiment arc chart ---
    plot_sentiment_arcs(cluster_contents, cluster_order, FIGURES_DIR)

    # --- Combined summary figure ---
    plot_cluster_summary(
        cluster_contents,
        dynasty_stats, baseline,
        topic_stats,
        author_stats, authors,
        cluster_order, FIGURES_DIR,
    )

    # --- Dynasty console summary ---
    n_lines = 4
    print(f"\n--- Dynasty dominance per cluster ---")
    print(f"{'C':>3}  {'Dominant':>8}  {'Song':>6}  {'Ming':>6}  "
          f"{'Tang':>6}  {'Yuan':>6}  {'Jin':>6}  {'Other':>6}  {'Size':>8}")
    print("-" * 68)
    for s in dynasty_stats:
        p = s["dynasty_props"]
        print(f"{s['cluster_id']:>3}  {s['dominant_dynasty']:>8}  "
              f"{p['Song']*100:>5.1f}%  {p['Ming']*100:>5.1f}%  "
              f"{p['Tang']*100:>5.1f}%  {p['Yuan']*100:>5.1f}%  "
              f"{p['Jin']*100:>5.1f}%  {p['Other']*100:>5.1f}%  "
              f"{s['size']:>8,}")


if __name__ == "__main__":
    main()
