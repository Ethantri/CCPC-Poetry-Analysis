#!/usr/bin/env python3
"""
Advanced Cultural Significance Analysis of CCPC Classical Chinese Poetry
========================================================================

Six PhD-level computational analyses that reveal deep cultural patterns:

1. THEMATIC EVOLUTION STREAMGRAPH — NMF topic modelling on character bigrams
   tracks how poetic themes rise and fall across dynasties.

2. CHARACTER CULTURAL ASSOCIATION NETWORK — Pointwise Mutual Information (PMI)
   surfaces the most "surprisingly" co-occurring character pairs, revealing
   deep cultural metaphor clusters (山-水, 風-月, 君-臣).

3. LEXICAL INNOVATION TIMELINE — Measures vocabulary richness, hapax legomena
   ratios, and character novelty to identify which dynasties drove linguistic
   innovation.

4. DYNASTY STYLISTIC DNA RADAR — Multi-dimensional fingerprints comparing each
   dynasty across 8 orthogonal stylistic axes.

5. POET CONSTELLATION MAP — Builds a force-directed similarity network of the
   top 60 poets coloured by dynasty, revealing cross-dynasty influence.

6. INTRA-POEM EMOTIONAL ARC — Tracks line-by-line sentiment trajectories
   within quatrains (lines 1→4), showing how different dynasties structure
   the emotional arc of a poem.

All 127,683 poems are used where feasible; embedding-heavy analyses sub-sample.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from math import log2
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_CSV  = Path("CCPC/sentiment_outputs/ccpc_poem_sentiment_scores.csv")
OUT_DIR   = Path("CCPC/advanced_analysis_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Dynasty ordering ─────────────────────────────────────────────────────────
DYNASTY_ORDER = ["NanBei", "Sui", "Tang", "Liao", "Song", "Jin", "Yuan", "Ming", "Qing"]
DYNASTY_YEARS = {"NanBei": 420, "Sui": 581, "Tang": 618, "Liao": 907,
                 "Song": 960, "Jin": 1115, "Yuan": 1271, "Ming": 1368, "Qing": 1644}

# ─── Premium colour palette ───────────────────────────────────────────────────
DYNASTY_CMAP = {
    "NanBei": "#8ecae6", "Sui": "#219ebc", "Tang": "#e63946",
    "Liao": "#f4a261", "Song": "#2a9d8f", "Jin": "#e9c46a",
    "Yuan": "#264653", "Ming": "#6a4c93", "Qing": "#f77f00"
}
TOPIC_PALETTE = [
    "#e63946", "#457b9d", "#2a9d8f", "#e9c46a", "#6a4c93",
    "#f4a261", "#264653", "#d62828", "#1d3557", "#a8dadc"
]
BG_COLOR   = "#0d1117"
TEXT_COLOR  = "#c9d1d9"
GRID_COLOR  = "#21262d"
ACCENT      = "#58a6ff"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.edgecolor":   GRID_COLOR,
    "axes.labelcolor":  TEXT_COLOR,
    "text.color":       TEXT_COLOR,
    "xtick.color":      TEXT_COLOR,
    "ytick.color":      TEXT_COLOR,
    "grid.color":       GRID_COLOR,
    "grid.alpha":       0.3,
    "font.size":        12,
    "axes.titlesize":   16,
    "axes.titleweight": "bold",
})

# Try to use a font that supports Chinese characters
for font in ["PingFang SC", "Heiti SC", "STHeiti", "SimHei", "Arial Unicode MS"]:
    try:
        plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False


def load_data() -> pd.DataFrame:
    """Load the full sentiment-scored CSV."""
    print("Loading full dataset …")
    df = pd.read_csv(DATA_CSV, low_memory=False)
    df = df[df["dynasty"].isin(DYNASTY_ORDER)].copy()
    df["dynasty"] = pd.Categorical(df["dynasty"], categories=DYNASTY_ORDER, ordered=True)
    df["content"] = df["content"].fillna("").astype(str)
    print(f"  → {len(df):,} poems across {df['dynasty'].nunique()} dynasties")
    return df


def extract_chars(content: str) -> List[str]:
    """Extract only CJK ideograph characters from a string."""
    return re.findall(r"[\u4e00-\u9fff]", content)


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 1: Thematic Evolution Streamgraph (NMF on character bigrams)
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_1_thematic_evolution(df: pd.DataFrame) -> None:
    print("\n══ Analysis 1: Thematic Evolution Streamgraph ══")

    # Build texts as space-separated character bigrams
    def to_bigrams(content: str) -> str:
        chars = extract_chars(content)
        return " ".join(f"{chars[i]}{chars[i+1]}" for i in range(len(chars) - 1))

    texts = df["content"].apply(to_bigrams)

    print("  Building TF-IDF matrix on character bigrams …")
    tfidf = TfidfVectorizer(
        max_features=5000,
        min_df=20,
        max_df=0.7,
        token_pattern=r"(?u)\b\w\w+\b"
    )
    X = tfidf.fit_transform(texts)

    n_topics = 8
    print(f"  Running NMF with {n_topics} topics …")
    nmf = NMF(n_components=n_topics, random_state=42, max_iter=400)
    W = nmf.fit_transform(X)           # poems × topics
    H = nmf.components_                 # topics × features
    feature_names = tfidf.get_feature_names_out()

    # Label each topic by its top-3 bigrams
    topic_labels = []
    for t in range(n_topics):
        top_idx = H[t].argsort()[::-1][:3]
        label = " · ".join(feature_names[i] for i in top_idx)
        topic_labels.append(label)
        print(f"    Topic {t}: {label}")

    # Aggregate topic weights by dynasty
    topic_cols = [f"topic_{i}" for i in range(n_topics)]
    for i in range(n_topics):
        df[topic_cols[i]] = W[:, i]

    dynasty_topics = df.groupby("dynasty", observed=False)[topic_cols].mean()

    # Normalize to 100 % per dynasty (show relative thematic emphasis)
    dynasty_topics_pct = dynasty_topics.div(dynasty_topics.sum(axis=1), axis=0) * 100

    # ── Plot streamgraph ──
    fig, ax = plt.subplots(figsize=(16, 8))
    x = np.arange(len(DYNASTY_ORDER))
    y_stack = np.array([dynasty_topics_pct[c].values for c in topic_cols])

    ax.stackplot(x, y_stack, labels=topic_labels,
                 colors=TOPIC_PALETTE[:n_topics], alpha=0.85, baseline="wiggle")

    ax.set_xticks(x)
    ax.set_xticklabels(DYNASTY_ORDER, fontsize=13, fontweight="bold")
    ax.set_ylabel("Relative Thematic Prevalence", fontsize=13)
    ax.set_title("Thematic Evolution Across Chinese Dynasties\n"
                 "(NMF Topic Modelling on Character Bigrams)", fontsize=18, pad=20)

    # Legend outside
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left",
              bbox_to_anchor=(1.01, 1), frameon=False, fontsize=10)
    ax.set_xlim(0, len(DYNASTY_ORDER) - 1)
    ax.grid(axis="x", alpha=0.2)
    ax.set_yticks([])

    fig.tight_layout()
    path = OUT_DIR / "01_thematic_evolution_streamgraph.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")

    # clean up temp columns
    df.drop(columns=topic_cols, inplace=True, errors="ignore")


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 2: Character Cultural Association Network (PMI)
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_2_character_network(df: pd.DataFrame) -> None:
    print("\n══ Analysis 2: Character Cultural Association Network (PMI) ══")

    N = len(df)
    char_doc_freq: Counter = Counter()          # how many poems contain char c
    pair_doc_freq: Counter = Counter()           # how many poems contain pair (a,b)

    print("  Counting character and pair frequencies …")
    for content in df["content"]:
        chars = list(set(extract_chars(content)))
        for c in chars:
            char_doc_freq[c] += 1
        for a, b in combinations(sorted(chars), 2):
            pair_doc_freq[(a, b)] += 1

    # Filter to characters appearing in ≥ 200 poems
    MIN_CHAR_FREQ = 200
    MIN_PAIR_FREQ = 80
    valid_chars = {c for c, f in char_doc_freq.items() if f >= MIN_CHAR_FREQ}
    print(f"  Characters above threshold: {len(valid_chars)}")

    # Compute PMI for each valid pair
    print("  Computing Pointwise Mutual Information …")
    pmi_scores: List[Tuple[str, str, float]] = []
    for (a, b), fab in pair_doc_freq.items():
        if a not in valid_chars or b not in valid_chars:
            continue
        if fab < MIN_PAIR_FREQ:
            continue
        pa = char_doc_freq[a] / N
        pb = char_doc_freq[b] / N
        pab = fab / N
        pmi = log2(pab / (pa * pb))
        if pmi > 0:
            pmi_scores.append((a, b, pmi))

    pmi_scores.sort(key=lambda x: -x[2])
    top_pairs = pmi_scores[:120]
    print(f"  Top PMI pairs: {len(top_pairs)}")
    for a, b, p in top_pairs[:10]:
        print(f"    {a}–{b}  PMI={p:.3f}")

    # Build graph
    G = nx.Graph()
    for a, b, pmi in top_pairs:
        G.add_edge(a, b, weight=pmi)

    # Only keep the largest connected component for cleanliness
    if nx.number_connected_components(G) > 1:
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()

    # Node sizing by degree centrality; colouring by betweenness
    deg = dict(G.degree())
    betw = nx.betweenness_centrality(G, weight="weight")
    node_sizes = [300 + deg[n] * 120 for n in G.nodes()]
    node_colors = [betw[n] for n in G.nodes()]

    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(edge_weights) if edge_weights else 1
    edge_widths = [0.5 + 2.5 * (w / max_w) for w in edge_weights]
    edge_alphas = [0.15 + 0.55 * (w / max_w) for w in edge_weights]

    fig, ax = plt.subplots(figsize=(18, 18))
    pos = nx.spring_layout(G, k=1.8, iterations=80, seed=42, weight="weight")

    # Draw edges
    for (u, v), width, alpha in zip(G.edges(), edge_widths, edge_alphas):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=ACCENT, linewidth=width, alpha=alpha, zorder=1)

    # Draw nodes
    sc = ax.scatter([pos[n][0] for n in G.nodes()],
                    [pos[n][1] for n in G.nodes()],
                    s=node_sizes, c=node_colors, cmap="YlOrRd",
                    edgecolors="#ffffff", linewidths=0.8, zorder=2, alpha=0.9)

    # Labels
    for n in G.nodes():
        ax.annotate(n, pos[n], fontsize=13, ha="center", va="center",
                    fontweight="bold", color="#ffffff", zorder=3)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.4, pad=0.02)
    cbar.set_label("Betweenness Centrality (cultural bridging importance)", fontsize=11)
    ax.set_title("Cultural Association Network of Chinese Poetic Characters\n"
                 "(edges = statistically surprising co-occurrence via PMI)",
                 fontsize=20, pad=20)
    ax.axis("off")

    fig.tight_layout()
    path = OUT_DIR / "02_character_PMI_network.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 3: Lexical Innovation Timeline
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_3_lexical_innovation(df: pd.DataFrame) -> None:
    print("\n══ Analysis 3: Lexical Innovation Timeline ══")

    results = []
    cumulative_vocab: set = set()

    for dynasty in DYNASTY_ORDER:
        ddf = df[df["dynasty"] == dynasty]
        if ddf.empty:
            continue
        all_chars = []
        for content in ddf["content"]:
            all_chars.extend(extract_chars(content))

        total_tokens = len(all_chars)
        vocab = set(all_chars)
        vocab_size = len(vocab)
        ttr = vocab_size / total_tokens if total_tokens else 0

        # Hapax legomena ratio (chars that appear exactly once)
        freq = Counter(all_chars)
        hapax = sum(1 for c, f in freq.items() if f == 1)
        hapax_ratio = hapax / vocab_size if vocab_size else 0

        # Novel characters — chars not seen in any earlier dynasty
        novel = vocab - cumulative_vocab
        novelty_ratio = len(novel) / vocab_size if vocab_size else 0
        cumulative_vocab |= vocab

        results.append({
            "dynasty": dynasty,
            "year": DYNASTY_YEARS[dynasty],
            "n_poems": len(ddf),
            "total_tokens": total_tokens,
            "vocab_size": vocab_size,
            "ttr": ttr,
            "hapax_ratio": hapax_ratio,
            "novel_chars": len(novel),
            "novelty_ratio": novelty_ratio,
        })
        print(f"  {dynasty:>8s}  vocab={vocab_size:>5,}  TTR={ttr:.4f}  "
              f"hapax%={hapax_ratio:.3f}  novel={len(novel):>4,} ({novelty_ratio:.3f})")

    rdf = pd.DataFrame(results)
    rdf.to_csv(OUT_DIR / "03_lexical_metrics.csv", index=False)

    # ── Dual-axis plot ──
    fig, ax1 = plt.subplots(figsize=(15, 7))
    x = np.arange(len(rdf))
    width = 0.35

    # Bar: novel character count
    bars = ax1.bar(x - width/2, rdf["novel_chars"], width,
                   color="#e63946", alpha=0.85, label="Novel Characters Introduced", zorder=3)
    ax1.set_ylabel("Novel Characters (first appearance in dynasty)", fontsize=12, color="#e63946")
    ax1.tick_params(axis="y", labelcolor="#e63946")

    # Bar: vocab size (lighter)
    ax1.bar(x + width/2, rdf["vocab_size"], width,
            color="#457b9d", alpha=0.5, label="Total Vocabulary Size", zorder=2)

    ax2 = ax1.twinx()
    ax2.plot(x, rdf["ttr"], "o-", color="#2a9d8f", linewidth=2.5,
             markersize=9, label="Type-Token Ratio (TTR)", zorder=4)
    ax2.plot(x, rdf["hapax_ratio"], "s--", color="#e9c46a", linewidth=2,
             markersize=8, label="Hapax Legomena Ratio", zorder=4)
    ax2.set_ylabel("Ratio", fontsize=12, color=TEXT_COLOR)
    ax2.tick_params(axis="y", labelcolor=TEXT_COLOR)
    ax2.set_ylim(0, max(rdf["ttr"].max(), rdf["hapax_ratio"].max()) * 1.3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(rdf["dynasty"], fontsize=12, fontweight="bold")
    ax1.set_title("Lexical Innovation Across Chinese Dynasties\n"
                  "(Vocabulary Novelty, Diversity & Hapax Ratios)",
                  fontsize=18, pad=20)

    # Merged legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True,
               facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=10)

    ax1.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    path = OUT_DIR / "03_lexical_innovation_timeline.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 4: Dynasty Stylistic DNA Radar
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_4_dynasty_radar(df: pd.DataFrame) -> None:
    print("\n══ Analysis 4: Dynasty Stylistic DNA Radar ══")

    metrics: Dict[str, Dict[str, float]] = {}

    for dynasty in DYNASTY_ORDER:
        ddf = df[df["dynasty"] == dynasty]
        if ddf.empty:
            continue

        all_chars_lists = []
        lengths = []
        unique_ratios = []
        line_variances = []
        sentiments = ddf["sentiment_score"].dropna().values

        for content in ddf["content"]:
            chars = extract_chars(content)
            lines = [l.strip() for l in content.split("|") if l.strip()]
            all_chars_lists.append(chars)
            lengths.append(len(chars))
            if chars:
                unique_ratios.append(len(set(chars)) / len(chars))
            if len(lines) > 1:
                line_variances.append(np.var([len(extract_chars(l)) for l in lines]))

        all_chars_flat = [c for lst in all_chars_lists for c in lst]
        vocab = set(all_chars_flat)
        freq = Counter(all_chars_flat)

        metrics[dynasty] = {
            "Vocabulary Richness": len(vocab) / max(len(all_chars_flat), 1),
            "Avg Poem Length": np.mean(lengths) if lengths else 0,
            "Lexical Diversity": np.mean(unique_ratios) if unique_ratios else 0,
            "Structural Regularity": 1.0 / (1.0 + np.mean(line_variances)) if line_variances else 0,
            "Sentiment Positivity": np.mean(sentiments) / 100.0 if len(sentiments) else 0.5,
            "Sentiment Variance": np.std(sentiments) / 50.0 if len(sentiments) else 0,
            "Hapax Intensity": sum(1 for c, f in freq.items() if f == 1) / max(len(vocab), 1),
            "Author Diversity": ddf["author"].nunique() / max(len(ddf), 1) * 100,
        }

    radar_df = pd.DataFrame(metrics).T
    # Normalize each axis to [0, 1]
    scaler = MinMaxScaler()
    radar_scaled = pd.DataFrame(
        scaler.fit_transform(radar_df),
        columns=radar_df.columns, index=radar_df.index
    )

    categories = list(radar_scaled.columns)
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    ax.set_facecolor(BG_COLOR)
    fig.set_facecolor(BG_COLOR)

    for dynasty in DYNASTY_ORDER:
        if dynasty not in radar_scaled.index:
            continue
        values = radar_scaled.loc[dynasty].values.tolist()
        values += values[:1]
        color = DYNASTY_CMAP.get(dynasty, "#888888")
        ax.plot(angles, values, "o-", linewidth=2, label=dynasty, color=color, markersize=5)
        ax.fill(angles, values, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_yticklabels([])
    ax.set_title("Dynasty Stylistic DNA\n(Normalised Multi-Dimensional Fingerprint)",
                 fontsize=20, pad=30, color=TEXT_COLOR)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=11)

    fig.tight_layout()
    path = OUT_DIR / "04_dynasty_stylistic_radar.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 5: Poet Constellation Map (Similarity Network)
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_5_poet_network(df: pd.DataFrame) -> None:
    print("\n══ Analysis 5: Poet Constellation Map ══")

    # Only consider poets with ≥ 30 poems for statistical reliability
    poet_counts = df["author"].value_counts()
    top_poets = poet_counts[poet_counts >= 30].index[:60]
    print(f"  Selecting top {len(top_poets)} most prolific poets")

    # Build per-poet keyword frequency vectors
    poet_keywords: Dict[str, Counter] = {}
    poet_dynasty: Dict[str, str] = {}
    for poet in top_poets:
        pdf = df[df["author"] == poet]
        poet_dynasty[poet] = pdf["dynasty"].mode().iloc[0] if not pdf["dynasty"].mode().empty else "Unknown"
        kw_counter: Counter = Counter()
        for raw in pdf["keywords"].dropna():
            for kw in str(raw).split():
                kw = kw.strip()
                if len(kw) >= 2:
                    kw_counter[kw] += 1
        poet_keywords[poet] = kw_counter

    # Build vocabulary of all keywords
    all_kws = set()
    for c in poet_keywords.values():
        all_kws |= set(c.keys())
    all_kws = sorted(all_kws)
    kw_to_idx = {kw: i for i, kw in enumerate(all_kws)}

    # Vectorize
    vecs = np.zeros((len(top_poets), len(all_kws)))
    for i, poet in enumerate(top_poets):
        for kw, cnt in poet_keywords[poet].items():
            vecs[i, kw_to_idx[kw]] = cnt
    # L2 normalize
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vecs_norm = vecs / norms

    # Cosine similarity
    sim_matrix = vecs_norm @ vecs_norm.T

    # Build graph: edge if similarity > threshold
    threshold = np.percentile(sim_matrix[sim_matrix < 0.999], 85)
    G = nx.Graph()
    for i, poet_a in enumerate(top_poets):
        G.add_node(poet_a, dynasty=poet_dynasty[poet_a])
    for i in range(len(top_poets)):
        for j in range(i + 1, len(top_poets)):
            if sim_matrix[i, j] > threshold:
                G.add_edge(top_poets[i], top_poets[j], weight=float(sim_matrix[i, j]))

    # Remove isolated nodes
    isolated = [n for n in G.nodes() if G.degree(n) == 0]
    G.remove_nodes_from(isolated)
    print(f"  Network: {G.number_of_nodes()} poets, {G.number_of_edges()} edges")

    pos = nx.spring_layout(G, k=2.5, iterations=100, seed=42, weight="weight")
    fig, ax = plt.subplots(figsize=(18, 16))

    # Draw edges
    for u, v, d in G.edges(data=True):
        w = d["weight"]
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=ACCENT, alpha=0.1 + 0.4 * w, linewidth=0.5 + 2 * w, zorder=1)

    # Draw nodes coloured by dynasty
    for node in G.nodes():
        dynasty = G.nodes[node].get("dynasty", "Unknown")
        color = DYNASTY_CMAP.get(dynasty, "#888888")
        size = 200 + G.degree(node) * 80
        ax.scatter(pos[node][0], pos[node][1], s=size, c=color,
                   edgecolors="#ffffff", linewidths=0.8, zorder=2, alpha=0.9)
        ax.annotate(node, pos[node], fontsize=9, ha="center", va="bottom",
                    xytext=(0, 8), textcoords="offset points",
                    fontweight="bold", color="#e6edf3", zorder=3)

    # Dynasty legend
    legend_handles = [Line2D([0], [0], marker="o", color=BG_COLOR,
                             markerfacecolor=c, markersize=12, label=d)
                      for d, c in DYNASTY_CMAP.items() if d in {G.nodes[n].get("dynasty") for n in G.nodes()}]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True,
              facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=11, title="Dynasty",
              title_fontsize=12)

    ax.set_title("Poet Constellation Map\n"
                 "(Keyword-based stylistic similarity; node size = connectivity)",
                 fontsize=20, pad=20)
    ax.axis("off")
    fig.tight_layout()
    path = OUT_DIR / "05_poet_constellation_network.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 6: Intra-Poem Emotional Arc Trajectories
# ═══════════════════════════════════════════════════════════════════════════════

def analysis_6_emotional_arc(df: pd.DataFrame) -> None:
    print("\n══ Analysis 6: Intra-Poem Emotional Arc ══")
    from snownlp import SnowNLP

    # Sub-sample to keep runtime manageable (scoring ~20k lines)
    sample = df.sample(n=min(5000, len(df)), random_state=42).copy()

    print(f"  Scoring {len(sample)} poems line-by-line with SnowNLP …")
    dynasty_arcs: Dict[str, List[List[float]]] = defaultdict(list)

    for _, row in sample.iterrows():
        lines = [l.strip() for l in str(row["content"]).split("|") if l.strip()]
        if len(lines) != 4:
            continue
        scores = []
        for line in lines:
            chars = "".join(extract_chars(line))
            if not chars:
                scores.append(0.5)
            else:
                scores.append(float(SnowNLP(chars).sentiments))
        dynasty_arcs[row["dynasty"]].append(scores)

    # Aggregate: mean sentiment at each line position per dynasty
    fig, ax = plt.subplots(figsize=(14, 8))
    x_pos = [1, 2, 3, 4]
    line_labels = ["Line 1\n(起 qǐ · Opening)", "Line 2\n(承 chéng · Continuation)",
                   "Line 3\n(转 zhuǎn · Turn)", "Line 4\n(合 hé · Conclusion)"]

    for dynasty in DYNASTY_ORDER:
        arcs = dynasty_arcs.get(dynasty, [])
        if not arcs:
            continue
        avg_arc = np.mean(arcs, axis=0) * 100  # to 0-100 scale
        color = DYNASTY_CMAP.get(dynasty, "#888888")
        ax.plot(x_pos, avg_arc, "o-", color=color, linewidth=2.5,
                markersize=10, label=f"{dynasty} (n={len(arcs)})", alpha=0.85)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(line_labels, fontsize=12)
    ax.set_ylabel("Average Sentiment (0 = negative, 100 = positive)", fontsize=12)
    ax.set_title("Intra-Poem Emotional Arc by Dynasty\n"
                 "(How sentiment flows through the four lines 起承转合 of a quatrain)",
                 fontsize=18, pad=20)
    ax.legend(loc="upper right", frameon=True,
              facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    ax.set_xlim(0.5, 4.5)

    fig.tight_layout()
    path = OUT_DIR / "06_emotional_arc_by_dynasty.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    df = load_data()

    analysis_1_thematic_evolution(df)
    analysis_2_character_network(df)
    analysis_3_lexical_innovation(df)
    analysis_4_dynasty_radar(df)
    analysis_5_poet_network(df)
    analysis_6_emotional_arc(df)

    print("\n" + "=" * 60)
    print("All 6 analyses complete!")
    print(f"Outputs saved to:  {OUT_DIR.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
