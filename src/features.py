from __future__ import annotations

import pandas as pd


def _safe_to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", utc=False)


def _text_stats(s: pd.Series) -> pd.DataFrame:
    s = s.fillna("").astype(str)
    return pd.DataFrame(
        {
            f"{s.name}__len": s.str.len(),
            f"{s.name}__words": s.str.split().str.len(),
            f"{s.name}__digits": s.str.count(r"\d"),
            f"{s.name}__spaces": s.str.count(r"\s"),
            f"{s.name}__unique_ratio": s.apply(lambda x: len(set(x)) / max(len(x), 1)),
        }
    )


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "last_dt" in out.columns:
        dt = _safe_to_datetime(out["last_dt"])
        out["last_dt_year"] = dt.dt.year
        out["last_dt_month"] = dt.dt.month
        out["last_dt_day"] = dt.dt.day
        out["last_dt_dayofweek"] = dt.dt.dayofweek
        out["last_dt_quarter"] = dt.dt.quarter
        out["last_dt_is_month_end"] = dt.dt.is_month_end.astype("float")
        out["last_dt_is_month_start"] = dt.dt.is_month_start.astype("float")
        max_dt = dt.max()
        if pd.notna(max_dt):
            out["last_dt_days_before_max"] = (max_dt - dt).dt.days

    text_cols = [c for c in ["name", "host_name", "location", "type_house"] if c in out.columns]
    for col in text_cols:
        out[col] = out[col].fillna("").astype(str)
        stats = _text_stats(out[col])
        out = pd.concat([out, stats], axis=1)

    parts = []
    for col in [c for c in ["name", "host_name", "location", "type_house", "location_cluster"] if c in out.columns]:
        parts.append(out[col].fillna("").astype(str))
    if parts:
        text_all = parts[0]
        for p in parts[1:]:
            text_all = text_all + " " + p
        out["text_all"] = text_all
    else:
        out["text_all"] = ""

    return out


def make_model_frame(df: pd.DataFrame, id_col: str, target_col: str | None = None) -> pd.DataFrame:
    out = add_derived_features(df)

    # Keep engineered features, not the raw high-cardinality text/date columns.
    raw_drop = [
        id_col,
        "name",
        "host_name",
        "location",
        "type_house",
        "last_dt",
    ]
    if target_col:
        raw_drop.append(target_col)

    out = out.drop(columns=[c for c in raw_drop if c in out.columns], errors="ignore")
    return out
