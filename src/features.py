"""Build the customer-level modelling table: SQL aggregates + pandas application ratios."""
import duckdb
import numpy as np
import pandas as pd

from src.config import DB_PATH, FEATURES_PATH, ROOT

DAYS_EMPLOYED_SENTINEL = 365243  # placeholder used for pensioners / unemployed


def application_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # DAYS_EMPLOYED uses 365243 (~1000 years) as a "not employed" code: keep the signal as a flag,
    # remove the fake number so it doesn't dominate bins and ratios.
    df["FLAG_NOT_EMPLOYED"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).astype(int)
    df.loc[df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL, "DAYS_EMPLOYED"] = np.nan

    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["YEARS_EMPLOYED"] = -df["DAYS_EMPLOYED"] / 365.25
    df["EMPLOYED_TO_AGE"] = df["YEARS_EMPLOYED"] / df["AGE_YEARS"]
    df["CREDIT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TO_GOODS"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    df["CREDIT_TERM_MONTHS"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_N_MISSING"] = ext.isna().sum(axis=1)
    df["BUR_DEBT_TO_INCOME"] = df["bur_active_debt"] / df["AMT_INCOME_TOTAL"]
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def build(base_table: str = "application_train") -> pd.DataFrame:
    sql = (ROOT / "sql" / "customer_features.sql").read_text().replace("{base_table}", base_table)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute(sql).df()
    con.close()
    return application_features(df)


def main() -> None:
    df = build("application_train")
    # pandas 'object'/'string' columns -> category-friendly strings
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype("string")
    df.to_parquet(FEATURES_PATH, index=False)
    print(f"features: {df.shape[0]:,} rows x {df.shape[1]} cols -> {FEATURES_PATH}")
    # Kaggle's unlabelled application_test = a separate later batch of applicants, used for drift monitoring
    t = build("application_test")
    for c in t.select_dtypes(include=["object", "string"]).columns:
        t[c] = t[c].astype("string")
    t.to_parquet(FEATURES_PATH.with_name("features_test.parquet"), index=False)
    print(f"monitoring batch: {t.shape[0]:,} rows")


if __name__ == "__main__":
    main()
