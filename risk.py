import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.request import urlopen

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
SHA = "b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871"
GERMAN = "checking months history purpose amount savings employment installment status guarantor residence property age other_plans housing credits job dependents telephone foreign label".split()
HOME = "AMT_INCOME_TOTAL AMT_CREDIT AMT_ANNUITY AMT_GOODS_PRICE EXT_SOURCE_2 EXT_SOURCE_3 NAME_CONTRACT_TYPE NAME_INCOME_TYPE".split()


def load(source):
    if source == "home":
        df = pd.read_csv("data/application_train.csv", usecols=HOME + ["SK_ID_CURR", "TARGET"])
        if df.SK_ID_CURR.isna().any() or not df.SK_ID_CURR.is_unique:
            raise ValueError("Missing or duplicate application ID")
        if not df.TARGET.isin([0, 1]).all():
            raise ValueError("Expected binary TARGET")
        return df[HOME], df.TARGET.astype(int)
    path = Path("data/german.data")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            raw = zipfile.ZipFile(io.BytesIO(response.read())).read("german.data")
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Unexpected UCI download")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected UCI file")
    df = pd.read_csv(path, sep=r"\s+", names=GERMAN)
    return df.drop(columns=["label", "age", "status", "foreign"]), (df.label == 2).astype(int)


def split(x, y):
    dev, test = train_test_split(x.index, test_size=.2, stratify=y, random_state=42)
    train, val = train_test_split(dev, test_size=.25, stratify=y.loc[dev], random_state=42)
    return train, val, test


def pipeline(x):
    numeric = x.select_dtypes("number").columns.tolist()
    categorical = [c for c in x if c not in numeric]
    prep = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore")), categorical)])
    return make_pipeline(prep, LogisticRegression(max_iter=1500))


def metrics(y, p):
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                brier=brier_score_loss(y, p))


def train(source):
    x, y = load(source)
    tr, val, test = split(x, y)
    model = pipeline(x.loc[tr]).fit(x.loc[tr], y.loc[tr])
    p = model.predict_proba(x.loc[val])[:, 1]
    report = dict(dataset=source, train=len(tr), validation=len(val), reserved=len(test),
                  features=list(x), train_positive_rate=y.loc[tr].mean(),
                  missing_train=x.loc[tr].isna().sum().to_dict(),
                  constant=metrics(y.loc[val], [y.loc[tr].mean()] * len(val)),
                  logistic=metrics(y.loc[val], p))
    for folder in ("artifacts", "reports"):
        Path(folder).mkdir(exist_ok=True)
    joblib.dump(model, f"artifacts/{source}.joblib")
    result = json.dumps(report, indent=2)
    Path(f"reports/{source}.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["german", "home"])
    train(parser.parse_args().source)
