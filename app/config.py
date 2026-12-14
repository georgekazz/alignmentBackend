"""Application settings, read once from the environment (and an optional .env file)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("alignme")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

_DEFAULT_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://localhost",
    "http://127.0.0.1",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://192.168.6.123:8000",
    "http://alignment.okfn.gr",
    "https://alignment.okfn.gr",
]
_DEV_SECRET = "dev-only-insecure-secret-change-me"


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def _list(name: str, default: List[str]) -> List[str]:
    v = os.getenv(name)
    return [x.strip() for x in v.split(",") if x.strip()] if v else list(default)


@dataclass(frozen=True)
class Settings:
    # database
    db_host: str = os.getenv("DB_HOST", "localhost")
    db_port: str = os.getenv("DB_PORT", "3306")
    db_user: str = os.getenv("DB_USER", "root")
    db_password: str = os.getenv("DB_PASSWORD", "")
    db_name: str = os.getenv("DB_NAME", "alignmedb")
    database_url: str = os.getenv("DATABASE_URL", "")  # overrides the DB_* values (tests use sqlite)
    sql_echo: bool = _bool("SQL_ECHO", False)

    # auth
    secret_key: str = os.getenv("SECRET_KEY") or _DEV_SECRET
    algorithm: str = "HS256"
    token_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "480"))
    min_password_length: int = 8

    # http
    cors_origins: List[str] = field(default_factory=lambda: _list("CORS_ORIGINS", _DEFAULT_ORIGINS))

    # storage
    upload_dir: str = os.getenv("UPLOAD_DIR", os.path.join(BASE_DIR, "uploads"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))

    # matching
    preferred_lang: str = os.getenv("PREFERRED_LANG", "el")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    matcher_cache_size: int = int(os.getenv("MATCHER_CACHE_SIZE", "6"))

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"mysql+pymysql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"


settings = Settings()

if settings.secret_key == _DEV_SECRET:
    log.warning("SECRET_KEY is not set: using an insecure development key. Set SECRET_KEY in production.")
