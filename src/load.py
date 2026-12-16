"""Load the raw Home Credit CSVs into a single DuckDB database."""
import duckdb

from src.config import DATA_DIR, DB_PATH

TABLES = [
    "application_train",
    "application_test",
    "bureau",
    "bureau_balance",
    "previous_application",
    "installments_payments",
    "credit_card_balance",
    "POS_CASH_balance",
]


def main() -> None:
    con = duckdb.connect(str(DB_PATH))
    for t in TABLES:
        path = (DATA_DIR / f"{t}.csv").as_posix()
        con.execute(
            f"CREATE OR REPLACE TABLE {t.lower()} AS "
            f"SELECT * FROM read_csv_auto('{path}', sample_size=-1)"
        )
        n = con.execute(f"SELECT COUNT(*) FROM {t.lower()}").fetchone()[0]
        print(f"{t:<24}{n:>12,} rows")
    con.close()


if __name__ == "__main__":
    main()
