from __future__ import annotations
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    x_bearer_token: str = os.getenv("X_BEARER_TOKEN", "").strip()
    default_model_name: str = os.getenv(
        "DEFAULT_MODEL_NAME", "w11wo/indonesian-roberta-base-sentiment-classifier"
    ).strip()
    data_dir: str = os.getenv("DATA_DIR", "data").strip()

def get_settings() -> Settings:
    s = Settings()
    if not s.x_bearer_token:
        raise RuntimeError("Missing X_BEARER_TOKEN. Put it in .env (see .env.example).")
    return s