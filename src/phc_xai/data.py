"""PostgreSQL access for authorised analysis."""
from typing import Dict, Optional
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text

from .config import DB_CONFIG

engine = create_engine(
    f"postgresql+psycopg2://{DB_CONFIG['user']}:{quote_plus(DB_CONFIG['password'])}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}",
    future=True,
    pool_pre_ping=True  # Test connections before using
)


def fq(schema: str, table: str) -> str:
    """Fully qualify table name with schema and quotes."""
    return f'"{schema}"."{table}"'


def qdf(sql: str, params: Optional[Dict] = None) -> pd.DataFrame:
    """Execute SQL query and return DataFrame."""
    with engine.connect() as conn:
        conn.execute(text(f'SET search_path TO "{DB_CONFIG["schema"]}", public'))
        return pd.read_sql(text(sql), conn, params=params)
