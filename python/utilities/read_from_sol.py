import io
import os
import subprocess

import pandas as pd


def read_from_sol(sql_query):
    username = os.getenv("SOL_USERNAME")

    command = f"""
python3 -c "
import pyodbc
import pandas as pd
import sys

conn = pyodbc.connect('DSN=climat')
df = pd.read_sql('''{sql_query}''', conn)
df.to_csv(sys.stdout, index=False)
conn.close()
"
"""

    result = subprocess.run(
        ["ssh", f"{username}@sol3", command],
        check=False, capture_output=True,
        text=True,
    )

    return pd.read_csv(io.StringIO(result.stdout))