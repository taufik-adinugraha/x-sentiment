from __future__ import annotations
from pathlib import Path
import pandas as pd

def write_summary(df: pd.DataFrame, influencers: pd.DataFrame, out_dir: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    sentiment_counts = df["sentiment_label"].value_counts(dropna=False).to_dict()
    top_infl = influencers.head(20)[["author_id", "username", "name", "influence_score", "followers", "engagement", "dominant_sentiment", "top_topics"]]

    lines = []
    lines.append("# X Sentinel Report\n")
    lines.append("## Sentiment distribution\n")
    for k, v in sentiment_counts.items():
        lines.append(f"- **{k}**: {v}\n")

    lines.append("\n## Top influencers (top 20)\n")
    lines.append(top_infl.to_markdown(index=False))
    lines.append("\n")

    (Path(out_dir) / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
