"""Build SQL features and compare nested models on a shared validation split."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

import risk

SQL = Path(__file__).resolve().parent / "sql"
RATIOS = ["credit_to_income", "annuity_to_income", "credit_to_goods", "annuity_to_credit"]
HISTORY = ["bureau_count", "debt_to_credit", "paid_installments", "late_payment_rate",
           "mean_days_late"]
TABLES = {
    "application_train": ["SK_ID_CURR", "TARGET", *risk.HOME],
    "bureau": ["SK_ID_CURR", "SK_ID_BUREAU", "DAYS_CREDIT", "DAYS_CREDIT_UPDATE",
               "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"],
    "installments_payments": [
        "SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER",
        "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"
    ],
}


def german_features(x):
    if not x.index.is_unique or not (x[["months", "amount"]] > 0).all().all():
        raise ValueError("Expected unique rows and positive loan amounts and terms")
    with closing(sqlite3.connect(":memory:")) as db:
        x[["months", "amount"]].to_sql("applications", db, index_label="row_num")
        extra = pd.read_sql_query((SQL / "german.sql").read_text(), db, index_col="row_num")
    return x.join(extra, validate="one_to_one")


def copy_csv(cursor, directory, table, columns):
    """Stream selected CSV fields as text so decimal amounts survive the round trip."""
    from psycopg import sql

    path = directory / (table + ".csv")
    chunks = pd.read_csv(path, usecols=columns, dtype=str, chunksize=100_000)
    statement = sql.SQL("COPY {} FROM STDIN WITH (FORMAT CSV)").format(sql.Identifier(table))
    ids = []
    with chunks, cursor.copy(statement) as stream:
        for chunk in chunks:
            # pandas reads in source column order. Match schema.sql explicitly.
            rows = chunk[columns].copy()
            if table == "application_train":
                rows.insert(0, "row_num", chunk.index)
                ids.extend(rows.SK_ID_CURR.astype("int64"))
            stream.write(rows.to_csv(index=False, header=False, lineterminator="\n"))
    return ids


def home_features(directory, dsn):
    """Use a dedicated session. All three staging tables disappear on disconnect."""
    import psycopg

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL search_path TO pg_temp, pg_catalog")
        cur.execute((SQL / "schema.sql").read_text())
        for table, columns in TABLES.items():
            ids = copy_csv(cur, directory, table, columns)
            if table == "application_train":
                expected = ids
        cur.execute((SQL / "features.sql").read_text())
        frame = pd.DataFrame.from_records(cur.fetchall(), columns=[c.name for c in cur.description])

    if not expected or frame.sk_id_curr.tolist() != expected or not frame.sk_id_curr.is_unique:
        raise ValueError("Expected exactly one ordered row per application")
    frame = frame.rename(columns={c.lower(): c for c in risk.HOME})
    # Keep all-null numeric features numeric even in small extracts.
    for name in risk.HOME[:-2] + RATIOS + HISTORY:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    return frame[risk.HOME + RATIOS + HISTORY], frame.target


def compare(source, x, y):
    train, val, test = risk.split(x, y)
    if source == "home":
        groups = [("application", risk.HOME), ("ratios", RATIOS), ("history", HISTORY)]
    else:
        groups = [("application", list(x.columns)), ("monthly_principal", ["principal_per_month"]),
                  ("term_and_interaction", ["term_band", "amount_x_months"])]
        x = german_features(x)
    if np.isinf(x.select_dtypes("number").to_numpy(dtype=float)).any():
        raise ValueError("Non-finite features other than missing values")

    variants = {}
    fields = []
    for name, added in groups:
        fields.extend(added)
        train_x = x.loc[train, fields]
        model = risk.pipeline(train_x).fit(train_x, y.loc[train])
        probabilities = model.predict_proba(x.loc[val, fields])[:, 1]
        variants[name] = dict(added=added, n_features=len(fields),
                              **risk.metrics(y.loc[val], probabilities))
    return dict(dataset=source, train=len(train), validation=len(val), reserved=len(test),
                variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["german", "home"])
    args = parser.parse_args()
    if args.source == "home":
        missing = [f"{name}.csv" for name in TABLES if not Path("data", name + ".csv").is_file()]
        if missing:
            parser.error("Missing in data/ " + ", ".join(missing))
        dsn = os.environ.get("CREDIT_RISK_DSN")
        if not dsn:
            parser.error("Set CREDIT_RISK_DSN to a PostgreSQL connection string")
        x, y = home_features(Path("data"), dsn)
    else:
        x, y = risk.load("german")
    report = json.dumps(compare(args.source, x, y), indent=2, allow_nan=False)
    Path("reports").mkdir(exist_ok=True)
    Path("reports", f"{args.source}_features.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
