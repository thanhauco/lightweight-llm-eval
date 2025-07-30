import sqlite3
import hashlib
import json
import os
from typing import Optional, Dict, Any

class CompletionCache:
    """SQLite-based cache for LLM completions to save costs and time."""
    
    def __init__(self, db_path: str = ".eval_cache.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS completions (
                    hash TEXT PRIMARY KEY,
                    provider TEXT,
                    model TEXT,
                    prompt TEXT,
                    completion TEXT,
                    metadata TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()

    def _get_hash(self, provider: str, model: str, prompt: str, **kwargs) -> str:
        # Create a stable hash of the request
        payload = {
            "provider": provider,
            "model": model,
            "prompt": prompt,
            "kwargs": {k: v for k, v in kwargs.items() if k != "api_key"}
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, provider: str, model: str, prompt: str, **kwargs) -> Optional[str]:
        h = self._get_hash(provider, model, prompt, **kwargs)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT completion FROM completions WHERE hash = ?", 
                (h,)
            )
            row = cursor.fetchone()
            return row[0] if row else None

    def set(self, provider: str, model: str, prompt: str, completion: str, **kwargs):
        h = self._get_hash(provider, model, prompt, **kwargs)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO completions (hash, provider, model, prompt, completion, metadata) VALUES (?, ?, ?, ?, ?, ?)",
                (h, provider, model, prompt, completion, json.dumps(kwargs))
            )
            conn.commit()
