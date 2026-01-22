# X Sentinel (Indonesia)

Monitor opinion on X:
- Ingest tweets from X API v2
- Indonesian sentiment inference (Transformers)
- Wordclouds
- Influencer graph + ranking table + topics per influencer
- Streamlit dashboard

## Project Structure

```
x-sentinel/
  README.md
  pyproject.toml
  .env.example
  streamlit_app.py
  scripts/
    run_pipeline.py
  xsentinel/
    __init__.py
    cli.py
    config.py
    x_client.py
    storage.py
    preprocess.py
    sentiment.py
    influence.py
    topics.py
    viz.py
    report.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e .
cp .env.example .env
# fill X_BEARER_TOKEN in .env
```

## Quickstart (CLI)

Fetch tweets for the last 7 days (X recent search):

```bash
python -m xsentinel.cli fetch \
  --query "(prabowo OR pemerintah OR dpr) lang:id -is:retweet" \
  --max 800 \
  --out data/raw.parquet
```

Run full analysis:

```bash
python -m xsentinel.cli analyze \
  --in data/raw.parquet \
  --outdir data/out
```

## Dashboard

```bash
streamlit run streamlit_app.py
```

## Notes

This uses Tweepy + X API v2 patterns. See Tweepy v2 examples for auth and recent search usage.

Rate limits depend on your X API access tier.

## Pipeline

### Pipeline Diagram (High-Level)

```
X Platform (Public Posts / Users)
    │
    │ X API v2 (Recent Search)
    │ OAuth2 App-only (Bearer Token)
    ▼
Data Ingestion (tweepy.Client.search())
    │
    │ JSON
    ▼
Raw Storage Layer (Parquet, pandas + pyarrow)
    │
    ▼
Text Preprocessing (cleaning, normalize ID, regex)
    │
    ▼
Sentiment Classification (Indo RoBERTa / IndoBERT, 🤗 Transformers + Torch)
    │
    ▼
Interaction Graph (mentions / replies / RT, NetworkX DiGraph)
    │
    ▼
Influencer Scoring (followers + engagement, centrality metrics)
    │
    ▼
Opinion / Topic Mining (TF-IDF keywords, scikit-learn)
    │
    ▼
Visualization & Output (wordclouds / graph / CSV, matplotlib / wordcloud)
    │
    ▼
Interactive Dashboard (Streamlit)
```

### Step 1 — Data Ingestion (X → Python)

**What happens:**

Pull public Indonesian-language posts from X.

Collect:
- Post text
- Author info
- Engagement metrics
- Mentions, replies, retweets

**Tooling:**

| Purpose | Tool |
|---------|------|
| X API access | X API v2 |
| Auth | OAuth 2.0 Bearer Token |
| Client | Tweepy (tweepy.Client) |

**Code module:** `xsentinel/x_client.py`

**Why Tweepy?**
- Officially maintained
- Clean v2 endpoint support
- Built-in rate-limit handling

### Step 2 — Raw Data Storage

**What happens:**

- Convert JSON → tabular structure
- Save to disk for reproducibility & reruns

**Tooling:**

| Purpose | Tool |
|---------|------|
| DataFrame | pandas |
| Columnar storage | Parquet (pyarrow) |

**Why Parquet?**
- Faster than CSV
- Smaller size
- Ideal for analytics pipelines

**Output:** `data/raw.parquet`

### Step 3 — Text Preprocessing

**What happens:**

Remove:
- URLs
- Mentions
- Excessive whitespace

Preserve hashtags (important for Indonesian discourse).

**Tooling:**

| Purpose | Tool |
|---------|------|
| Text cleanup | regex (Python) |

**Code module:** `xsentinel/preprocess.py`

### Step 4 — Sentiment Analysis (Indonesia-specific)

**What happens:**

Each post → sentiment:
- Positive
- Neutral
- Negative

Probability score attached.

**Tooling:**

| Purpose | Tool |
|---------|------|
| NLP model | Indonesian RoBERTa / IndoBERTweet |
| Inference | 🤗 Transformers |
| Backend | PyTorch |

**Why Transformers?**
- Much better for Indonesian slang, politics, sarcasm
- Outperforms lexicon-based approaches

**Code module:** `xsentinel/sentiment.py`

### Step 5 — Interaction Graph Construction

**What happens:**

Build a directed graph:
- Nodes = users
- Edges = mentions / replies / retweets
- Edge weights reflect interaction strength

**Tooling:**

| Purpose | Tool |
|---------|------|
| Graph structure | NetworkX (DiGraph) |

**Why graph?**

Influence is not just follower count — it's position in conversation flow.

**Code module:** `xsentinel/influence.py` → `build_interaction_graph()`

### Step 6 — Influencer Scoring

**What happens:**

Each user gets an influence score:

```
Influence = 0.4 × Followers
          + 0.3 × Engagement
          + 0.2 × PageRank
          + 0.1 × Betweenness
```

**Tooling:**

| Metric | Tool |
|--------|------|
| Engagement | pandas |
| PageRank | NetworkX |
| Betweenness | NetworkX |

**Output:** `data/out/influencers.csv`

This answers: "Which influencer has more influence and how much?"

### Step 7 — Opinion / Topic Detection

**What happens:**

- Aggregate posts per influencer
- Extract top keywords & bigrams
- Represent dominant opinion themes

**Tooling:**

| Purpose | Tool |
|---------|------|
| Keyword extraction | TF-IDF |
| Vectorizer | scikit-learn |

**Output column:** `top_topics = "harga beras, ekonomi nasional, subsidi, ..."`

**Code module:** `xsentinel/topics.py`

### Step 8 — Visualization

**What happens:**

Word clouds:
- All posts
- Positive / neutral / negative

Influencer network graph

**Tooling:**

| Visualization | Tool |
|---------------|------|
| Word cloud | wordcloud |
| Graph plot | matplotlib + NetworkX |

**Outputs:**
- `wordcloud_all.png`
- `wordcloud_positive.png`
- `wordcloud_negative.png`
- `influencer_graph.png`

### Step 9 — Reporting & Dashboard

**What happens:**

Generate:
- Markdown report
- CSV tables
- Interactive dashboard for exploration

**Tooling:**

| Purpose | Tool |
|---------|------|
| Report | pandas + markdown |
| Dashboard | Streamlit |

**Features:**
- Filter tweets
- Sort influencers
- Visual sentiment distribution
