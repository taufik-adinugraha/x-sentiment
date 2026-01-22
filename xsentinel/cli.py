from __future__ import annotations
import argparse
from pathlib import Path

from .config import get_settings
from .x_client import make_client, fetch_recent
from .storage import save_parquet, load_parquet, save_csv
from .sentiment import add_sentiment, SentimentConfig
from .influence import build_interaction_graph, compute_influencers
from .topics import add_influencer_topics
from .viz import save_wordclouds_by_sentiment, save_influencer_graph
from .report import write_summary

def cmd_fetch(args: argparse.Namespace) -> None:
    s = get_settings()
    client = make_client(s.x_bearer_token)
    rows = fetch_recent(client, query=args.query, max_results_total=args.max, per_request=args.per_request)
    save_parquet(rows, args.out)
    print(f"Saved {len(rows)} tweets to {args.out}")

def cmd_analyze(args: argparse.Namespace) -> None:
    s = get_settings()
    df = load_parquet(args.in_path)

    # sentiment
    df = add_sentiment(df, SentimentConfig(model_name=args.model or s.default_model_name, device=args.device))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    save_parquet(df.to_dict(orient="records"), str(outdir / "tweets_scored.parquet"))

    # graph + influencers
    G = build_interaction_graph(df)
    infl = compute_influencers(df, G)
    infl = add_influencer_topics(df, infl, top_k=8)

    save_csv(infl, str(outdir / "influencers.csv"))

    # visuals
    save_wordclouds_by_sentiment(df, str(outdir))
    save_influencer_graph(G, infl, str(outdir / "influencer_graph.png"), top_n=args.top_n_graph)

    # report
    write_summary(df, infl, str(outdir))

    print(f"Done. Outputs in: {outdir}")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xsentinel")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fetch", help="Fetch recent tweets from X API v2")
    pf.add_argument("--query", required=True, help="X query (recommend adding lang:id)")
    pf.add_argument("--max", type=int, default=500)
    pf.add_argument("--per-request", type=int, default=100)
    pf.add_argument("--out", required=True, help="Output parquet path")
    pf.set_defaults(func=cmd_fetch)

    pa = sub.add_parser("analyze", help="Run sentiment + influencer analysis")
    pa.add_argument("--in", dest="in_path", required=True, help="Input parquet path from fetch")
    pa.add_argument("--outdir", required=True, help="Output directory")
    pa.add_argument("--model", default="", help="Override HF model name (optional)")
    pa.add_argument("--device", type=int, default=-1, help="-1 CPU, 0 GPU")
    pa.add_argument("--top-n-graph", type=int, default=50)
    pa.set_defaults(func=cmd_analyze)

    return p

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
