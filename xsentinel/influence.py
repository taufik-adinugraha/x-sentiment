from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple, Dict, Any
import pandas as pd
import networkx as nx

def _safe_get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def build_interaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """
    Nodes: users (author_id, mentioned users if available)
    Edges: author -> mentioned, author -> replied_to, author -> retweeted_author
    """
    G = nx.DiGraph()

    for _, row in df.iterrows():
        author_id = str(row.get("author_id"))
        if not author_id or author_id == "nan":
            continue
        G.add_node(author_id)

        # mentions from entities.mentions
        mentions = _safe_get(row.to_dict(), "entities", "mentions", default=[]) or []
        for m in mentions:
            # only username is available unless expanded; we store as "u:username"
            uname = m.get("username")
            if uname:
                mid = f"u:{uname.lower()}"
                G.add_node(mid)
                G.add_edge(author_id, mid, type="mention", weight=1.0)

        # reply edge
        replied_to = row.get("in_reply_to_user_id")
        if pd.notna(replied_to):
            rid = str(int(replied_to)) if str(replied_to).endswith(".0") else str(replied_to)
            G.add_node(rid)
            G.add_edge(author_id, rid, type="reply", weight=1.5)

        # retweet edge (if referenced_tweets contains "retweeted")
        refs = row.get("referenced_tweets")
        if isinstance(refs, list):
            for r in refs:
                if r.get("type") == "retweeted":
                    # we generally need expansions for original author; if missing, we still tag
                    G.add_edge(author_id, "retweet_target_unknown", type="retweet", weight=2.0)

    return G

@dataclass
class InfluenceWeights:
    followers: float = 0.40
    engagement: float = 0.30
    pagerank: float = 0.20
    betweenness: float = 0.10

def _minmax(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    mn, mx = s.min(), s.max()
    if mn == mx:
        return pd.Series([0.0] * len(s), index=s.index)
    return (s - mn) / (mx - mn)

def compute_influencers(df: pd.DataFrame, G: nx.DiGraph, w: InfluenceWeights = InfluenceWeights()) -> pd.DataFrame:
    """
    Output columns:
      author_id, username, name, followers, tweets, engagement, pagerank, betweenness, influence_score,
      dominant_sentiment, top_topics
    """
    df = df.copy()

    # author metadata from _author.*
    df["author_followers"] = df["_author.public_metrics.followers_count"].fillna(0).astype(float)
    df["author_username"] = df["_author.username"].fillna("").astype(str)
    df["author_name"] = df["_author.name"].fillna("").astype(str)

    # engagement proxy: sum of retweet_count + reply_count + like_count + quote_count
    def eng(row) -> float:
        pm = row.get("public_metrics") or {}
        if isinstance(pm, dict):
            return float(pm.get("retweet_count", 0) + pm.get("reply_count", 0) + pm.get("like_count", 0) + pm.get("quote_count", 0))
        return 0.0

    df["engagement"] = df.apply(eng, axis=1)

    # aggregate per author_id
    agg = df.groupby("author_id", dropna=True).agg(
        username=("author_username", "first"),
        name=("author_name", "first"),
        followers=("author_followers", "max"),
        tweets=("id", "count"),
        engagement=("engagement", "sum"),
        dominant_sentiment=("sentiment_label", lambda x: x.value_counts().index[0] if len(x) else "unknown"),
    ).reset_index()

    # graph centralities (only for numeric-looking ids)
    pr = nx.pagerank(G, alpha=0.85, weight="weight") if G.number_of_nodes() else {}
    btw = nx.betweenness_centrality(G, normalized=True, weight="weight") if G.number_of_nodes() else {}

    agg["pagerank"] = agg["author_id"].astype(str).map(lambda k: float(pr.get(str(k), 0.0)))
    agg["betweenness"] = agg["author_id"].astype(str).map(lambda k: float(btw.get(str(k), 0.0)))

    # normalize
    nf = _minmax(agg["followers"].astype(float))
    ne = _minmax(agg["engagement"].astype(float))
    npr = _minmax(agg["pagerank"].astype(float))
    nbtw = _minmax(agg["betweenness"].astype(float))

    agg["influence_score"] = (
        w.followers * nf +
        w.engagement * ne +
        w.pagerank * npr +
        w.betweenness * nbtw
    )

    agg = agg.sort_values("influence_score", ascending=False).reset_index(drop=True)
    return agg
