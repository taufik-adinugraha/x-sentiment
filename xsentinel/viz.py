from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from wordcloud import WordCloud

def save_wordcloud(text: str, out_path: str, width: int = 1200, height: int = 700) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wc = WordCloud(width=width, height=height, background_color="white", collocations=False, max_words=200, prefer_horizontal=0.9).generate(text or " ")
    plt.figure(figsize=(12, 7))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def save_wordclouds_by_sentiment(df: pd.DataFrame, out_dir: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    all_text = " ".join(df["clean_text"].dropna().astype(str).tolist())
    save_wordcloud(all_text, str(Path(out_dir) / "wordcloud_all.png"))

    for label in ["positive", "neutral", "negative"]:
        subset = df[df["sentiment_label"] == label]
        text = " ".join(subset["clean_text"].dropna().astype(str).tolist())
        save_wordcloud(text, str(Path(out_dir) / f"wordcloud_{label}.png"))

def save_influencer_graph(G: nx.DiGraph, influencers: pd.DataFrame, out_path: str, top_n: int = 50) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # Focus graph on top influencers (by author_id)
    top_ids = set(influencers.head(top_n)["author_id"].astype(str).tolist())
    H = G.subgraph([n for n in G.nodes if str(n) in top_ids]).copy()

    plt.figure(figsize=(14, 10))
    if H.number_of_nodes() == 0:
        plt.text(0.5, 0.5, "No influencer nodes to plot", ha="center", va="center")
        plt.axis("off")
        plt.savefig(out_path, dpi=200)
        plt.close()
        return

    pos = nx.spring_layout(H, k=0.35, seed=42)
    sizes = []
    score_map = dict(zip(influencers["author_id"].astype(str), influencers["influence_score"].astype(float)))
    for n in H.nodes:
        sizes.append(300 + 4000 * float(score_map.get(str(n), 0.0)))

    nx.draw_networkx_nodes(H, pos, node_size=sizes, alpha=0.8)
    nx.draw_networkx_edges(H, pos, alpha=0.25, arrows=False)

    # labels: username if available
    label_map = dict(zip(influencers["author_id"].astype(str), influencers["username"].astype(str)))
    labels = {n: label_map.get(str(n), str(n)) for n in H.nodes}
    nx.draw_networkx_labels(H, pos, labels=labels, font_size=8)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
