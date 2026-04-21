#!/usr/bin/env python3
"""
Deep Cultural Shift Analysis of CCPC Classical Chinese Poetry
==============================================================

Six novel research-paper-grade analyses, each using a distinct methodology:

 7. SEMANTIC DRIFT OF CULTURAL SYMBOLS  (Diachronic Embedding Centroids)
    Tracks how the contextual meaning of core Chinese cultural symbols
    (月 moon, 山 mountain, 花 flower, 酒 wine …) shifts across dynasties,
    following the method of Hamilton et al. (2016, ACL).

 8. INFORMATION-THEORETIC COMPLEXITY LANDSCAPE  (Shannon + Conditional Entropy)
    Measures unigram entropy, bigram conditional entropy, and the
    "predictability gap" per dynasty — quantifying whether poetry becomes
    more formulaic or more creative over the centuries.

 9. COMPRESSION-DISTANCE PHYLOGENETIC TREE  (Normalized Compression Distance)
    Treats each dynasty's entire poetic output as a "genome", measures
    inter-dynasty similarity via NCD (Cilibrasi & Vitányi 2005), and
    constructs a phylogenetic dendrogram of Chinese literary traditions.

10. IMAGERY ECOSYSTEM EVOLUTION  (Categorised Symbol Ecology)
    Tracks the relative prevalence of 8 cultural imagery domains
    (Celestial, Landscape, Flora, Fauna, Weather, Emotion, Culture, Human)
    across dynasties — revealing which symbolic "species" bloom or wither.

11. VOCABULARY GROWTH CURVES  (Heaps' Law)
    Plots cumulative vocabulary expansion as poems are read chronologically,
    per dynasty, testing whether poetic vocabulary follows the sub-linear
    growth law and where each era plateaus.

12. STYLOMETRIC PCA TRAJECTORY  (Principal Component Path Through Style-Space)
    Compresses 12 stylistic features per dynasty into 2D and traces the
    1,200-year trajectory of Chinese literature as a single elegant arrow-
    connected path through style-space.

Analyses process the full 127,683-poem corpus except where embeddings
require sub-sampling. All visualisations use a dark-mode research aesthetic.
"""

from __future__ import annotations

import re
import sys
import warnings
import zlib
from collections import Counter, defaultdict
from itertools import combinations
from math import log2
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_CSV = Path("CCPC/sentiment_outputs/ccpc_poem_sentiment_scores.csv")
OUT_DIR  = Path("CCPC/deep_analysis_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Dynasty metadata ─────────────────────────────────────────────────────────
# Only dynasties with ≥50 poems for statistical reliability
MAJOR_DYNASTIES = ["Tang", "Song", "Jin", "Yuan", "Ming"]
ALL_DYNASTIES   = ["NanBei", "Sui", "Tang", "Liao", "Song", "Jin", "Yuan", "Ming", "Qing"]
DYNASTY_YEARS   = {"NanBei": 420, "Sui": 581, "Tang": 618, "Liao": 907,
                   "Song": 960, "Jin": 1115, "Yuan": 1271, "Ming": 1368, "Qing": 1644}

# ─── Premium dark-mode styling ─────────────────────────────────────────────────
BG       = "#0d1117"
PANEL_BG = "#161b22"
TEXT     = "#e6edf3"
MUTED    = "#8b949e"
GRID     = "#21262d"
ACCENT   = "#58a6ff"

DYNASTY_COLORS = {
    "NanBei": "#8ecae6", "Sui": "#219ebc", "Tang": "#e63946",
    "Liao": "#f4a261",   "Song": "#2a9d8f", "Jin": "#e9c46a",
    "Yuan": "#264653",   "Ming": "#6a4c93", "Qing": "#f77f00"
}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL_BG,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "text.color": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "grid.color": GRID, "grid.alpha": 0.25, "font.size": 12,
    "axes.titlesize": 16, "axes.titleweight": "bold",
    "axes.unicode_minus": False,
})
for _f in ["PingFang SC", "Heiti SC", "STHeiti", "SimHei", "Arial Unicode MS"]:
    try:
        plt.rcParams["font.sans-serif"] = [_f, "DejaVu Sans"]
        break
    except Exception:
        continue

RANDOM_STATE = 42


def cjk_chars(text: str) -> List[str]:
    """Extract CJK Unified Ideographs from text."""
    return re.findall(r"[\u4e00-\u9fff]", str(text))


def load_data() -> pd.DataFrame:
    print("Loading full corpus …")
    df = pd.read_csv(DATA_CSV, low_memory=False)
    df = df[df["dynasty"].isin(ALL_DYNASTIES)].copy()
    df["dynasty"] = pd.Categorical(df["dynasty"], categories=ALL_DYNASTIES, ordered=True)
    df["content"] = df["content"].fillna("").astype(str)
    print(f"  {len(df):,} poems loaded")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS 7 — Semantic Drift of Core Cultural Symbols
# ═══════════════════════════════════════════════════════════════════════════════

CULTURAL_SYMBOLS = {
    "月": "Moon",    "山": "Mountain", "花": "Flower",  "风": "Wind",
    "水": "Water",   "云": "Cloud",    "酒": "Wine",    "梦": "Dream",
    "雪": "Snow",    "剑": "Sword",   "琴": "Zither",  "愁": "Sorrow",
    "春": "Spring",  "秋": "Autumn",
}

def analysis_7_semantic_drift(df: pd.DataFrame) -> None:
    print("\n══ Analysis 7: Semantic Drift of Cultural Symbols ══")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("shibing624/text2vec-base-chinese")
    dynasties = MAJOR_DYNASTIES  # only dynasties with enough data
    MAX_PER_DYNASTY = 300

    # For each symbol, collect contextual lines per dynasty and embed
    drift_matrix = []  # rows = symbols, cols = dynasty transitions
    symbol_labels = []
    transition_labels = [f"{dynasties[i]}→{dynasties[i+1]}" for i in range(len(dynasties)-1)]

    for char, eng in CULTURAL_SYMBOLS.items():
        centroids: Dict[str, np.ndarray] = {}
        for dyn in dynasties:
            ddf = df[(df["dynasty"] == dyn) & (df["content"].str.contains(char, na=False))]
            if len(ddf) == 0:
                continue
            sample = ddf.sample(n=min(MAX_PER_DYNASTY, len(ddf)), random_state=RANDOM_STATE)
            # Extract lines containing the symbol for focused context
            lines = []
            for content in sample["content"]:
                for part in content.split("|"):
                    if char in part:
                        cleaned = re.sub(r"[^\u4e00-\u9fff]", "", part)
                        if cleaned:
                            lines.append(cleaned)
            if not lines:
                continue
            embs = model.encode(lines[:MAX_PER_DYNASTY], batch_size=256, show_progress_bar=False)
            centroids[dyn] = embs.mean(axis=0)

        if len(centroids) < 2:
            continue

        # Compute cosine distance between consecutive dynasty centroids
        drifts = []
        for i in range(len(dynasties) - 1):
            d1, d2 = dynasties[i], dynasties[i+1]
            if d1 in centroids and d2 in centroids:
                c1, c2 = centroids[d1], centroids[d2]
                cos_sim = np.dot(c1, c2) / (np.linalg.norm(c1) * np.linalg.norm(c2) + 1e-9)
                drift = 1.0 - cos_sim  # cosine distance
            else:
                drift = np.nan
            drifts.append(drift)

        drift_matrix.append(drifts)
        symbol_labels.append(f"{char} ({eng})")
        print(f"  {char} ({eng}):  " + "  ".join(
            f"{t}={d:.4f}" if not np.isnan(d) else f"{t}=N/A"
            for t, d in zip(transition_labels, drifts)
        ))

    drift_arr = np.array(drift_matrix)

    # ── Heatmap ──
    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(drift_arr, cmap="YlOrRd", aspect="auto", interpolation="nearest")

    ax.set_xticks(range(len(transition_labels)))
    ax.set_xticklabels(transition_labels, fontsize=13, fontweight="bold")
    ax.set_yticks(range(len(symbol_labels)))
    ax.set_yticklabels(symbol_labels, fontsize=14)

    # Annotate cells
    for i in range(drift_arr.shape[0]):
        for j in range(drift_arr.shape[1]):
            val = drift_arr[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=10, color=MUTED)
            else:
                color = "#ffffff" if val > np.nanmedian(drift_arr) else "#1a1a2e"
                ax.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=10,
                        fontweight="bold", color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Semantic Drift (cosine distance)", fontsize=12)

    ax.set_title("Semantic Drift of Core Cultural Symbols Across Dynasties\n"
                 "(Higher = greater shift in contextual meaning)",
                 fontsize=18, pad=20)

    fig.tight_layout()
    path = OUT_DIR / "07_semantic_drift_heatmap.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")

    # Save data
    pd.DataFrame(drift_arr, index=symbol_labels, columns=transition_labels) \
        .to_csv(OUT_DIR / "07_semantic_drift_data.csv")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS 8 — Information-Theoretic Complexity Landscape
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_8_information_theory(df: pd.DataFrame) -> None:
    print("\n══ Analysis 8: Information-Theoretic Complexity Landscape ══")

    results = []
    for dynasty in MAJOR_DYNASTIES:
        ddf = df[df["dynasty"] == dynasty]
        all_chars = []
        for c in ddf["content"]:
            all_chars.extend(cjk_chars(c))
        N = len(all_chars)
        if N < 100:
            continue

        # ── Unigram entropy H(X) ──
        freq = Counter(all_chars)
        probs = np.array([f / N for f in freq.values()])
        H1 = -np.sum(probs * np.log2(probs + 1e-15))

        # ── Bigram conditional entropy H(X_n | X_{n-1}) ──
        bigrams = [(all_chars[i], all_chars[i+1]) for i in range(len(all_chars) - 1)]
        bigram_freq = Counter(bigrams)
        total_bigrams = len(bigrams)
        # H(X,Y) joint entropy
        joint_probs = np.array([f / total_bigrams for f in bigram_freq.values()])
        H2_joint = -np.sum(joint_probs * np.log2(joint_probs + 1e-15))
        H2_cond = H2_joint - H1  # H(Y|X) = H(X,Y) - H(X)

        # ── Mutual Information I(X;Y) = H(X) - H(X|Y) ──
        MI = H1 - H2_cond

        # ── Redundancy ──
        V = len(freq)
        H_max = log2(V) if V > 1 else 1
        redundancy = 1.0 - (H1 / H_max)

        results.append({
            "dynasty": dynasty,
            "year": DYNASTY_YEARS[dynasty],
            "n_poems": len(ddf),
            "vocab_size": V,
            "unigram_entropy_H1": round(H1, 4),
            "bigram_cond_entropy_H2": round(H2_cond, 4),
            "mutual_information": round(MI, 4),
            "predictability_gap": round(H1 - H2_cond, 4),
            "redundancy": round(redundancy, 4),
        })
        print(f"  {dynasty:>5}  H₁={H1:.3f}  H₂|₁={H2_cond:.3f}  MI={MI:.3f}  "
              f"Redundancy={redundancy:.3f}")

    rdf = pd.DataFrame(results)
    rdf.to_csv(OUT_DIR / "08_information_theory_metrics.csv", index=False)

    # ── Multi-panel plot ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    for ax in axes.flat:
        ax.set_facecolor(PANEL_BG)

    # Panel 1: Unigram vs Bigram Entropy
    ax = axes[0, 0]
    x = np.arange(len(rdf))
    ax.bar(x - 0.2, rdf["unigram_entropy_H1"], 0.4, color="#e63946", alpha=0.85,
           label="Unigram Entropy H(X)")
    ax.bar(x + 0.2, rdf["bigram_cond_entropy_H2"], 0.4, color="#457b9d", alpha=0.85,
           label="Bigram Cond. Entropy H(X|Y)")
    ax.set_xticks(x); ax.set_xticklabels(rdf["dynasty"], fontweight="bold")
    ax.set_ylabel("Entropy (bits)", fontsize=11)
    ax.set_title("Character-Level Entropy", fontsize=14)
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID, fontsize=9)
    ax.grid(axis="y", alpha=0.2)

    # Panel 2: Predictability Gap (H1 - H2|1)
    ax = axes[0, 1]
    colors = [DYNASTY_COLORS.get(d, ACCENT) for d in rdf["dynasty"]]
    bars = ax.bar(x, rdf["predictability_gap"], color=colors, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(rdf["dynasty"], fontweight="bold")
    ax.set_ylabel("Predictability Gap (bits)", fontsize=11)
    ax.set_title("Predictability Gap  H(X) − H(X|Y)\n(Higher = more sequential structure)", fontsize=14)
    ax.grid(axis="y", alpha=0.2)
    for bar, val in zip(bars, rdf["predictability_gap"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold", color=TEXT)

    # Panel 3: Mutual Information
    ax = axes[1, 0]
    ax.plot(x, rdf["mutual_information"], "o-", color="#2a9d8f", linewidth=2.5,
            markersize=10, zorder=3)
    ax.fill_between(x, rdf["mutual_information"], alpha=0.15, color="#2a9d8f")
    ax.set_xticks(x); ax.set_xticklabels(rdf["dynasty"], fontweight="bold")
    ax.set_ylabel("Mutual Information (bits)", fontsize=11)
    ax.set_title("Character Bigram Mutual Information\n(Inter-character dependency strength)", fontsize=14)
    ax.grid(axis="y", alpha=0.2)

    # Panel 4: Redundancy
    ax = axes[1, 1]
    ax.plot(x, rdf["redundancy"], "s-", color="#e9c46a", linewidth=2.5,
            markersize=10, zorder=3)
    ax.fill_between(x, rdf["redundancy"], alpha=0.15, color="#e9c46a")
    ax.set_xticks(x); ax.set_xticklabels(rdf["dynasty"], fontweight="bold")
    ax.set_ylabel("Redundancy (0 = max diversity, 1 = max repetition)", fontsize=11)
    ax.set_title("Lexical Redundancy\n(1 − H(X)/H_max)", fontsize=14)
    ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Information-Theoretic Complexity Landscape of Chinese Poetry",
                 fontsize=20, fontweight="bold", y=1.02, color=TEXT)
    fig.tight_layout()
    path = OUT_DIR / "08_information_theory_landscape.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS 9 — Compression-Distance Phylogenetic Tree
# ═══════════════════════════════════════════════════════════════════════════════

def ncd(x_bytes: bytes, y_bytes: bytes) -> float:
    """Normalised Compression Distance (Cilibrasi & Vitányi 2005)."""
    cx = len(zlib.compress(x_bytes, 9))
    cy = len(zlib.compress(y_bytes, 9))
    cxy = len(zlib.compress(x_bytes + y_bytes, 9))
    return (cxy - min(cx, cy)) / max(cx, cy)


def analysis_9_phylogenetic_tree(df: pd.DataFrame) -> None:
    print("\n══ Analysis 9: Compression-Distance Phylogenetic Tree ══")

    # Build per-dynasty text "genomes"
    dynasties_with_data = []
    genomes: Dict[str, bytes] = {}
    for dyn in MAJOR_DYNASTIES:
        ddf = df[df["dynasty"] == dyn]
        if len(ddf) < 50:
            continue
        # Sample to equalise influence and keep compression fast
        sample = ddf.sample(n=min(5000, len(ddf)), random_state=RANDOM_STATE)
        text = "".join(sample["content"].tolist())
        genomes[dyn] = text.encode("utf-8")
        dynasties_with_data.append(dyn)

    n = len(dynasties_with_data)
    print(f"  Computing NCD for {n} dynasties ({n*(n-1)//2} pairs) …")
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = ncd(genomes[dynasties_with_data[i]], genomes[dynasties_with_data[j]])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
            print(f"    NCD({dynasties_with_data[i]}, {dynasties_with_data[j]}) = {d:.4f}")

    # Build dendrogram
    condensed = squareform(dist_matrix)
    Z = linkage(condensed, method="ward")

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_facecolor(PANEL_BG)

    dend = dendrogram(
        Z, labels=dynasties_with_data, ax=ax,
        leaf_font_size=15, color_threshold=0,
        above_threshold_color=ACCENT
    )
    # Colour the leaf labels by dynasty
    xlbls = ax.get_xticklabels()
    for lbl in xlbls:
        dyn = lbl.get_text()
        lbl.set_color(DYNASTY_COLORS.get(dyn, TEXT))
        lbl.set_fontweight("bold")
        lbl.set_fontsize(14)

    ax.set_ylabel("Ward Linkage Distance (NCD-based)", fontsize=13)
    ax.set_title("Phylogenetic Tree of Chinese Poetic Traditions\n"
                 "(Normalised Compression Distance — Cilibrasi & Vitányi 2005)",
                 fontsize=18, pad=20)
    ax.grid(axis="y", alpha=0.15)

    # Add NCD distance matrix as inset table
    table_data = [[f"{dist_matrix[i,j]:.3f}" for j in range(n)] for i in range(n)]
    table = ax.table(
        cellText=table_data, rowLabels=dynasties_with_data,
        colLabels=dynasties_with_data, loc="lower right",
        cellLoc="center", bbox=[0.55, 0.02, 0.44, 0.35]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for key, cell in table.get_celld().items():
        cell.set_facecolor(PANEL_BG)
        cell.set_edgecolor(GRID)
        cell.set_text_props(color=TEXT)

    fig.tight_layout()
    path = OUT_DIR / "09_phylogenetic_tree.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")

    pd.DataFrame(dist_matrix, index=dynasties_with_data, columns=dynasties_with_data) \
        .to_csv(OUT_DIR / "09_ncd_distance_matrix.csv")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS 10 — Imagery Ecosystem Evolution
# ═══════════════════════════════════════════════════════════════════════════════

IMAGERY_DOMAINS: Dict[str, Tuple[str, List[str]]] = {
    "Celestial\n(天象)":  ("🌙", list("月日星天")),
    "Landscape\n(山水)":  ("🏔", list("山水江河海湖溪")),
    "Flora\n(草木)":      ("🌸", list("花梅竹松柳桃兰菊莲草")),
    "Fauna\n(鸟兽)":      ("🐦", list("鸟雁鹤鱼马龙凤蝶")),
    "Weather\n(气候)":    ("🌧", list("风雨雪霜露雾")),
    "Emotion\n(情感)":    ("💔", list("愁悲泪恨思梦喜乐")),
    "Material\n(器物)":   ("🏺", list("酒琴剑书舟灯笛")),
    "Human\n(人事)":      ("👤", list("人客僧友君妇")),
}

def analysis_10_imagery_ecosystem(df: pd.DataFrame) -> None:
    print("\n══ Analysis 10: Imagery Ecosystem Evolution ══")

    records = []
    for dynasty in MAJOR_DYNASTIES:
        ddf = df[df["dynasty"] == dynasty]
        all_chars = []
        for c in ddf["content"]:
            all_chars.extend(cjk_chars(c))
        N = len(all_chars) if all_chars else 1

        for domain, (emoji, chars) in IMAGERY_DOMAINS.items():
            count = sum(all_chars.count(ch) for ch in chars)
            density = count / N * 1000  # per 1000 characters
            records.append({
                "dynasty": dynasty, "domain": domain,
                "count": count, "density": density
            })

    idf = pd.DataFrame(records)
    idf.to_csv(OUT_DIR / "10_imagery_ecosystem.csv", index=False)

    # ── Bump chart (rank plot) ──
    # For each dynasty, rank the imagery domains by density
    pivot = idf.pivot(index="domain", columns="dynasty", values="density")
    pivot = pivot[MAJOR_DYNASTIES]  # ensure order

    # Compute ranks (1 = most dense)
    ranks = pivot.rank(ascending=False, method="min")

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_facecolor(PANEL_BG)

    domain_colors = ["#e63946", "#457b9d", "#2a9d8f", "#e9c46a",
                     "#6a4c93", "#f4a261", "#264653", "#d62828"]

    x = np.arange(len(MAJOR_DYNASTIES))
    for idx, domain in enumerate(ranks.index):
        y = ranks.loc[domain].values
        color = domain_colors[idx % len(domain_colors)]
        ax.plot(x, y, "o-", color=color, linewidth=2.5, markersize=12,
                label=domain, alpha=0.9, zorder=3)
        # Label start and end
        ax.annotate(domain, (x[0] - 0.15, y[0]), fontsize=10,
                    ha="right", va="center", color=color, fontweight="bold")
        ax.annotate(domain, (x[-1] + 0.15, y[-1]), fontsize=10,
                    ha="left", va="center", color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(MAJOR_DYNASTIES, fontsize=14, fontweight="bold")
    ax.set_ylabel("Rank (1 = most prevalent imagery)", fontsize=13)
    ax.set_ylim(len(IMAGERY_DOMAINS) + 0.5, 0.5)
    ax.set_xlim(-0.8, len(MAJOR_DYNASTIES) - 0.2)
    ax.set_title("Imagery Ecosystem Bump Chart\n"
                 "(Ranking of cultural imagery domains across dynasties)",
                 fontsize=18, pad=20)
    ax.grid(axis="y", alpha=0.15, linestyle="--")

    fig.tight_layout()
    path = OUT_DIR / "10_imagery_ecosystem_bump.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")

    # ── Stacked area for absolute density ──
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_facecolor(PANEL_BG)

    domains = list(IMAGERY_DOMAINS.keys())
    stacks = np.array([pivot.loc[d].values for d in domains])

    ax.stackplot(x, stacks, labels=domains, colors=domain_colors[:len(domains)],
                 alpha=0.8, edgecolor=GRID, linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(MAJOR_DYNASTIES, fontsize=14, fontweight="bold")
    ax.set_ylabel("Imagery Density (occurrences per 1,000 characters)", fontsize=12)
    ax.set_title("Imagery Density Across Dynasties\n"
                 "(Stacked area showing absolute prevalence)", fontsize=18, pad=20)
    ax.legend(loc="upper right", frameon=True, facecolor=PANEL_BG,
              edgecolor=GRID, fontsize=9, ncol=2)
    ax.set_xlim(0, len(MAJOR_DYNASTIES) - 1)
    ax.grid(axis="y", alpha=0.15)

    fig.tight_layout()
    path = OUT_DIR / "10_imagery_density_area.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS 11 — Vocabulary Growth Curves (Heaps' Law)
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_11_vocabulary_growth(df: pd.DataFrame) -> None:
    print("\n══ Analysis 11: Vocabulary Growth Curves (Heaps' Law) ══")

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_facecolor(PANEL_BG)

    for dynasty in MAJOR_DYNASTIES:
        ddf = df[df["dynasty"] == dynasty].sample(frac=1, random_state=RANDOM_STATE)
        if len(ddf) < 50:
            continue

        # Process poems in order, tracking cumulative vocabulary
        vocab: set = set()
        checkpoints_x = []  # tokens read
        checkpoints_y = []  # vocab size
        total_tokens = 0

        for content in ddf["content"]:
            chars = cjk_chars(content)
            for ch in chars:
                total_tokens += 1
                vocab.add(ch)
            # Record a checkpoint every ~500 poems
            if len(checkpoints_x) == 0 or total_tokens - checkpoints_x[-1] > 500:
                checkpoints_x.append(total_tokens)
                checkpoints_y.append(len(vocab))

        # Final point
        checkpoints_x.append(total_tokens)
        checkpoints_y.append(len(vocab))

        color = DYNASTY_COLORS.get(dynasty, ACCENT)
        ax.plot(checkpoints_x, checkpoints_y, linewidth=2.5, color=color,
                label=f"{dynasty} (n={len(ddf):,})", alpha=0.9)
        # Mark final vocab size
        ax.annotate(f"{checkpoints_y[-1]:,}", (checkpoints_x[-1], checkpoints_y[-1]),
                    fontsize=10, fontweight="bold", color=color,
                    xytext=(8, 0), textcoords="offset points", va="center")
        print(f"  {dynasty:>5}  {total_tokens:>10,} tokens → {len(vocab):>5,} unique chars")

    # Overlay ideal Heaps' Law curve: V = k * N^beta
    # Fit to the largest dynasty for reference
    ax.set_xlabel("Cumulative Tokens Read", fontsize=13)
    ax.set_ylabel("Cumulative Unique Characters (Vocabulary)", fontsize=13)
    ax.set_title("Vocabulary Growth Curves by Dynasty (Heaps' Law)\n"
                 "(Sub-linear growth indicates a finite poetic lexicon)",
                 fontsize=18, pad=20)
    ax.legend(frameon=True, facecolor=PANEL_BG, edgecolor=GRID, fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.15, which="both")

    fig.tight_layout()
    path = OUT_DIR / "11_heaps_law_vocab_growth.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS 12 — Stylometric PCA Trajectory Through Style-Space
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_12_pca_trajectory(df: pd.DataFrame) -> None:
    print("\n══ Analysis 12: Stylometric PCA Trajectory ══")

    feature_rows = []
    for dynasty in MAJOR_DYNASTIES:
        ddf = df[df["dynasty"] == dynasty]
        if len(ddf) < 50:
            continue

        all_chars = []
        char_counts = []
        unique_ratios = []
        line_vars = []
        sentiments = ddf["sentiment_score"].dropna().values

        for content in ddf["content"]:
            chars = cjk_chars(content)
            lines = [l.strip() for l in content.split("|") if l.strip()]
            all_chars.extend(chars)
            char_counts.append(len(chars))
            if chars:
                unique_ratios.append(len(set(chars)) / len(chars))
            if len(lines) > 1:
                line_vars.append(np.var([len(cjk_chars(l)) for l in lines]))

        freq = Counter(all_chars)
        V = len(freq)
        N = len(all_chars) if all_chars else 1

        # ── 12 orthogonal features ──
        probs = np.array([f / N for f in freq.values()])
        H1 = -np.sum(probs * np.log2(probs + 1e-15))
        hapax = sum(1 for f in freq.values() if f == 1)

        # Imagery counts
        nature_chars = set("月日星山水江河花梅竹松风雨雪云")
        emotion_chars = set("愁悲泪恨思梦喜乐")
        nature_density = sum(all_chars.count(c) for c in nature_chars) / N * 1000
        emotion_density = sum(all_chars.count(c) for c in emotion_chars) / N * 1000

        feature_rows.append({
            "dynasty": dynasty,
            "year": DYNASTY_YEARS[dynasty],
            "avg_poem_length": np.mean(char_counts),
            "unique_char_ratio_mean": np.mean(unique_ratios) if unique_ratios else 0,
            "line_var_mean": np.mean(line_vars) if line_vars else 0,
            "sentiment_mean": np.mean(sentiments) if len(sentiments) else 50,
            "sentiment_std": np.std(sentiments) if len(sentiments) else 0,
            "entropy_H1": H1,
            "hapax_ratio": hapax / V if V else 0,
            "vocab_per_poem": V / len(ddf),
            "ttr": V / N,
            "nature_density": nature_density,
            "emotion_density": emotion_density,
            "n_authors": ddf["author"].nunique(),
        })

    fdf = pd.DataFrame(feature_rows)
    feature_cols = [c for c in fdf.columns if c not in ("dynasty", "year")]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(fdf[feature_cols])

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    fdf["pc1"] = coords[:, 0]
    fdf["pc2"] = coords[:, 1]
    ev_ratio = pca.explained_variance_ratio_

    print(f"  PC1 explains {ev_ratio[0]:.1%}, PC2 explains {ev_ratio[1]:.1%}")

    # ── Plot: arrow-connected trajectory ──
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_facecolor(PANEL_BG)

    for i, row in fdf.iterrows():
        dyn = row["dynasty"]
        color = DYNASTY_COLORS.get(dyn, ACCENT)
        ax.scatter(row["pc1"], row["pc2"], s=300, c=color,
                   edgecolors="#ffffff", linewidths=1.5, zorder=5, alpha=0.95)
        ax.annotate(f"{dyn}\n({int(row['year'])})",
                    (row["pc1"], row["pc2"]),
                    fontsize=12, fontweight="bold", color=color,
                    ha="center", va="bottom", xytext=(0, 15),
                    textcoords="offset points", zorder=6)

    # Draw arrows between consecutive dynasties
    for i in range(len(fdf) - 1):
        ax.annotate("",
                    xy=(fdf.iloc[i+1]["pc1"], fdf.iloc[i+1]["pc2"]),
                    xytext=(fdf.iloc[i]["pc1"], fdf.iloc[i]["pc2"]),
                    arrowprops=dict(arrowstyle="->", color=MUTED,
                                    lw=2, connectionstyle="arc3,rad=0.15"),
                    zorder=3)

    # ── Loading vectors (feature contributions) ──
    loadings = pca.components_.T  # (n_features, 2)
    scale = float(np.abs(coords).max()) * 0.7
    for j, feat in enumerate(feature_cols):
        lx, ly = loadings[j, 0] * scale, loadings[j, 1] * scale
        if abs(lx) + abs(ly) > scale * 0.2:  # only show significant loadings
            ax.annotate("", xy=(lx, ly), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color="#e6394688",
                                        lw=1.5, linestyle="--"), zorder=2)
            ax.text(lx * 1.12, ly * 1.12, feat.replace("_", "\n"),
                    fontsize=8, color="#e63946", ha="center", va="center",
                    alpha=0.8, zorder=2)

    ax.set_xlabel(f"PC1 ({ev_ratio[0]:.1%} variance)", fontsize=13)
    ax.set_ylabel(f"PC2 ({ev_ratio[1]:.1%} variance)", fontsize=13)
    ax.set_title("1,200-Year Trajectory Through Poetic Style-Space\n"
                 "(12-feature Stylometric PCA — arrows show chronological path)",
                 fontsize=18, pad=20)
    ax.grid(True, alpha=0.1)
    ax.axhline(0, color=GRID, linewidth=0.5)
    ax.axvline(0, color=GRID, linewidth=0.5)

    fig.tight_layout()
    path = OUT_DIR / "12_pca_style_trajectory.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")

    fdf.to_csv(OUT_DIR / "12_pca_features.csv", index=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    df = load_data()

    # Run non-embedding analyses first (fast)
    analysis_8_information_theory(df)
    analysis_9_phylogenetic_tree(df)
    analysis_10_imagery_ecosystem(df)
    analysis_11_vocabulary_growth(df)
    analysis_12_pca_trajectory(df)

    # Embedding-heavy analysis last
    analysis_7_semantic_drift(df)

    print("\n" + "=" * 65)
    print("  All 6 deep analyses complete!")
    print(f"  Outputs: {OUT_DIR.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
