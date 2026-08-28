"""
Fetch station names from Ingres, keyed by stno, using the same subprocess SSH + pyodbc
pattern as the existing `read_from_sol.py` in the offline pipeline.

*** You'll need to fix the query below before this does anything useful. ***
I don't know the actual table/column names for the station master data in your Ingres
schema, so `_QUERY` below is a placeholder — swap in whatever table actually holds
stno -> station name (possibly dba.ws, going by the tables mentioned in your other tools,
but I'm genuinely guessing at the column name).

This also requires network.csv to carry an "stno" column, which it doesn't currently — the
offline pipeline drops it (Add_Remove_Station.py's setup_data() trims `stations` down to
just ["east", "north"] before it becomes `network`). Easiest fix: change that line to
`stations = stations[["stno", "east", "north"]]` and regenerate network.csv.

Names are fetched once and cached to a local JSON file (STATION_DESIGN_NAMES_CACHE) so the
app doesn't SSH out on every request or even every restart — call refresh_station_names()
again (e.g. from a small cron/manual script) whenever you want to pick up new/renamed
stations.
"""
import io
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

# TODO: confirm the real table/column names for station master data.
_QUERY_TEMPLATE = """
SELECT stno, sname AS name
FROM dba.ws
WHERE stno IN ({stno_list})
"""


def _cache_path() -> Path:
    return Path(os.environ.get("STATION_DESIGN_NAMES_CACHE", "station_names_cache.json"))


def _run_query(sql: str) -> pd.DataFrame:
    username = os.getenv("SOL_USERNAME")
    command = f"""
python3 -c "
import pyodbc
import pandas as pd
import sys

conn = pyodbc.connect('DSN=climat')
df = pd.read_sql('''{sql}''', conn)
df.to_csv(sys.stdout, index=False)
conn.close()
"
"""
    result = subprocess.run(
        ["ssh", f"{username}@sol3", command],
        capture_output=True,
        text=True,
    )
    return pd.read_csv(io.StringIO(result.stdout))


def refresh_station_names(stnos: list) -> dict:
    """Queries Ingres for the given stnos and overwrites the local cache. Returns the
    resulting {stno: name} mapping."""
    if not stnos:
        return {}
    stno_list = ", ".join(str(int(s)) for s in stnos)
    df = _run_query(_QUERY_TEMPLATE.format(stno_list=stno_list))
    mapping = {int(row["stno"]): str(row["name"]) for _, row in df.iterrows()}
    _cache_path().write_text(json.dumps(mapping))
    return mapping


def load_cached_station_names() -> dict:
    """Reads the local cache without touching the network. Returns {} if no cache exists yet
    — the caller (data_loader) falls back gracefully to showing coordinates."""
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text())
        return {int(k): v for k, v in raw.items()}
    except (json.JSONDecodeError, ValueError):
        return {}
