from __future__ import annotations
import tweepy
from typing import Iterable, Dict, Any, Optional
from tqdm import tqdm

TWEET_FIELDS = [
    "id", "text", "created_at", "lang", "public_metrics", "author_id",
    "conversation_id", "in_reply_to_user_id", "referenced_tweets",
    "entities", "context_annotations", "source"
]
USER_FIELDS = ["id", "name", "username", "public_metrics", "verified", "location"]
EXPANSIONS = ["author_id", "referenced_tweets.id", "in_reply_to_user_id", "entities.mentions.username"]

def make_client(bearer_token: str) -> tweepy.Client:
    return tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)

def _index_includes(users: Optional[list]) -> Dict[str, Any]:
    out = {}
    if not users:
        return out
    for u in users:
        out[str(u.id)] = u.data if hasattr(u, "data") else dict(u)
    return out

def fetch_recent(
    client: tweepy.Client,
    query: str,
    max_results_total: int = 500,
    per_request: int = 100
) -> list[dict]:
    """
    Uses X API v2 recent search (last ~7 days) via Tweepy Client.
    """
    results: list[dict] = []
    next_token = None

    pbar = tqdm(total=max_results_total, desc="Fetching tweets")
    while len(results) < max_results_total:
        max_this = min(per_request, max_results_total - len(results))
        resp = client.search_recent_tweets(
            query=query,
            max_results=max_this,
            tweet_fields=TWEET_FIELDS,
            user_fields=USER_FIELDS,
            expansions=EXPANSIONS,
            next_token=next_token
        )
        if resp.data is None:
            break

        users_by_id = _index_includes(resp.includes.get("users") if resp.includes else None)

        for t in resp.data:
            d = t.data if hasattr(t, "data") else dict(t)
            author = users_by_id.get(str(d.get("author_id")), {})
            d["_author"] = author
            results.append(d)

        pbar.update(len(resp.data))
        next_token = resp.meta.get("next_token") if resp.meta else None
        if not next_token:
            break

    pbar.close()
    return results
