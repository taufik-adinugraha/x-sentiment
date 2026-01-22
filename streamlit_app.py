import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="X Sentinel (Indonesia)", layout="wide")

st.title("X Sentinel — Indonesia Opinion Monitor")

data_dir = st.sidebar.text_input("Output directory (from analyze)", value="data/out")
out = Path(data_dir)

tweets_path = out / "tweets_scored.parquet"
infl_path = out / "influencers.csv"

if not tweets_path.exists() or not infl_path.exists():
    st.warning("Run: python -m xsentinel.cli analyze --in data/raw.parquet --outdir data/out")
    st.stop()

df = pd.read_parquet(tweets_path)
infl = pd.read_csv(infl_path)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Sentiment distribution")
    st.bar_chart(df["sentiment_label"].value_counts())

with col2:
    st.subheader("Top influencers")
    st.dataframe(
        infl[["username", "name", "influence_score", "followers", "engagement", "dominant_sentiment", "top_topics"]].head(50),
        use_container_width=True
    )

st.subheader("Word clouds")
wc_cols = st.columns(4)
imgs = [
    ("All", out / "wordcloud_all.png"),
    ("Positive", out / "wordcloud_positive.png"),
    ("Neutral", out / "wordcloud_neutral.png"),
    ("Negative", out / "wordcloud_negative.png"),
]
for (label, p), c in zip(imgs, wc_cols):
    with c:
        st.caption(label)
        if p.exists():
            st.image(str(p), use_container_width=True)

st.subheader("Influencer network graph")
graph_path = out / "influencer_graph.png"
if graph_path.exists():
    st.image(str(graph_path), use_container_width=True)

st.markdown("""
### 🕸️ How to Read the Influence Network Graph

This network graph visualizes who influences whom in conversations on X (Twitter) around the selected topic.

#### 🔵 Nodes (Circles)

Each circle represents one X account.

- **Larger nodes = more influential**
- Influence is calculated from:
  - Follower count
  - Engagement (likes, replies, retweets)
  - Position in the conversation network (centrality)

A large node does not always mean the account is most talked to — it means the account has high overall impact.

#### ➡️ Edges (Arrows)

Arrows show interaction direction:

- **A → B** means A interacts with B through:
  - Mentioning
  - Replying
  - Retweeting
- Thicker / more frequent connections indicate stronger interaction

#### 🔁 Self-loops (Circles on a node)

Loops indicate:
- Self-retweets
- Replies within the same thread
- Internal amplification

These do not represent influence on others and should be interpreted cautiously.

#### 🧩 Clusters (Groups of nodes)

Groups of connected nodes indicate conversation clusters:

- **Dense clusters** → active discussion within a group
- **Isolated clusters** → siloed conversations
- **Many small clusters** → fragmented public discourse

#### 📡 How to Interpret Influence Patterns

- **Media accounts** often appear as large nodes with many outgoing connections → they broadcast information
- **Government accounts** often have fewer incoming links → they communicate more than they engage
- **Smaller nodes** can still be important if they connect different clusters → "bridges" between communities

#### ⚠️ Important Notes

- Influence ≠ popularity alone
- Engagement and network position matter more than followers
- This graph shows structure, not truth or sentiment accuracy

#### 💡 Analytical Tip

Ask these questions while exploring the graph:

- Who dominates attention?
- Are conversations centralized or fragmented?
- Who connects different groups?
- Are key actors engaging or just broadcasting?

This visualization is designed to support qualitative interpretation, not automated conclusions. Always combine it with sentiment trends, topic analysis, and time-based views.
""")

st.subheader("Explore tweets")
q = st.text_input("Filter contains text", value="")
view = df.copy()
if q.strip():
    view = view[view["clean_text"].str.contains(q, case=False, na=False)]
st.dataframe(
    view[["created_at", "_author.username", "clean_text", "sentiment_label", "sentiment_score"]].head(200),
    use_container_width=True
)

st.markdown("""
### 😊 Understanding Sentiment Label & Sentiment Score

This analysis uses an Indonesian-language AI model to estimate the emotional tone of each post.

#### 🏷️ Sentiment Label

The sentiment label is a categorical interpretation of the text:

- **🟢 Positive** → supportive, approving, or optimistic tone
- **⚪ Neutral** → informational, factual, or balanced tone
- **🔴 Negative** → critical, dissatisfied, or opposing tone

Each post receives one label, representing the model's best overall judgment.

The label answers: *"Is this post generally positive, neutral, or negative?"*

#### 🔢 Sentiment Score

The sentiment score is a confidence value between 0 and 1. It indicates how strongly the model believes the assigned label is correct.

**Examples:**
- Score **0.95** → very strong confidence
- Score **0.60** → moderate confidence
- Score **0.51** → weak confidence (borderline case)

The score answers: *"How confident is the model about this label?"*

#### 📌 How Label and Score Work Together

| Example | Label | Score | Interpretation |
|---------|-------|-------|----------------|
| "Kebijakan ini sangat membantu rakyat" | Positive | 0.92 | Strong positive opinion |
| "Pemerintah mengumumkan kebijakan baru" | Neutral | 0.81 | Informational |
| "Kebijakan ini mengecewakan" | Negative | 0.58 | Mild criticism |
| "Hmm… ya sudahlah" | Neutral | 0.52 | Ambiguous |

- A **high score** means the sentiment is clear
- A **low score** means the sentiment is ambiguous or mixed

#### ⚠️ Important Notes & Limitations

- Sentiment is about tone, not truth
- Sarcasm and humor may be misclassified
- Neutral does not mean "unimportant"
- A negative label does not imply hostility or misinformation

This tool detects emotional polarity, not factual accuracy or intent.

#### 📊 Aggregated Sentiment (Influencers & Topics)

For accounts or topics:

- **Dominant sentiment** is the most frequent label across posts
- Individual low-confidence posts have less impact on trends

This allows us to see overall emotional direction, not isolated reactions.
""")