import pandas as pd
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus
from functools import lru_cache
from config import DB_CONFIG


@lru_cache(maxsize=1)
def get_engine():
    """Create one reusable SQLAlchemy engine for read-only database access."""
    password = quote_plus(str(DB_CONFIG["password"]))
    connection_url = (
        f"mysql+pymysql://{DB_CONFIG['user']}:{password}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}"
        f"/{DB_CONFIG['database']}?charset=utf8mb4"
    )
    return create_engine(connection_url, pool_pre_ping=True, pool_recycle=1800, future=True)


def test_connection():
    with get_engine().connect() as connection:
        return connection.execute(text("SELECT VERSION()")).scalar()


def get_tables():
    query = text("""
        SELECT TABLE_NAME FROM information_schema.tables
        WHERE TABLE_SCHEMA = :database_name AND TABLE_TYPE = 'BASE TABLE'
        ORDER BY TABLE_NAME
    """)
    with get_engine().connect() as connection:
        result = connection.execute(query, {"database_name": DB_CONFIG["database"]})
        return [row[0] for row in result.fetchall()]


def load_table(table_name):
    """Load one validated table using SELECT only."""
    if table_name not in get_tables():
        raise ValueError(f"Unknown table: {table_name}")
    query = f"SELECT * FROM `{table_name}`"
    with get_engine().connect() as connection:
        return pd.read_sql_query(text(query), connection)


def get_table_summary(table_name):
    df = load_table(table_name)
    return {"table": table_name, "rows": len(df), "columns": len(df.columns),
            "column_names": df.columns.tolist(), "data_types": df.dtypes.astype(str).to_dict()}


def inspect_tables():
    return pd.DataFrame([{"table": t, "records": len(df), "columns": len(df.columns)}
                         for t in get_tables() for df in [load_table(t)]])


if __name__ == "__main__":
    print("Connected to MySQL version:", test_connection())
    print(inspect_tables().to_string(index=False))
