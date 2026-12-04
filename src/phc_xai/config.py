"""Set PostgreSQL parameters only in an authorised private environment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_CONFIG = {
    "host": os.getenv("PGHOST", "localhost"),
    "port": int(os.getenv("PGPORT", "5432")),
    "database": os.getenv("PGDATABASE", ""),
    "user": os.getenv("PGUSER", ""),
    "password": os.getenv("PGPASSWORD", ""),
    "schema": os.getenv("PGSCHEMA", ""),
}
MALE, FEMALE = "Male", "Female"
