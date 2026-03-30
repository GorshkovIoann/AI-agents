from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# 🔥 NEW
from catboost import CatBoostRegressor

from .llm import LLM
from .features import make_model_frame


@dataclass
class DataPlan:
    missing_strategy: str
    feature_notes: list[str]
    model_hints: list[str]


class DataAgent:
    def __init__(self, llm: LLM | None = None):
        self.llm = llm

    def analyze(self, df: pd.DataFrame, target_col: str) -> DataPlan:
        fallback = DataPlan(
            missing_strategy="median for numeric, most_frequent for categorical, parse last_dt into date parts",
            feature_notes=[
                "Parse last_dt into year/month/day/dayofweek/quarter flags",
                "Use text-length features for name/host_name/location/type_house",
                "Keep simple categorical encoding for cluster/type columns",
            ],
            model_hints=[
                "Ridge on one-hot tabular features is a strong baseline",
                "HistGradientBoostingRegressor on dense engineered features is a second baseline",
            ],
        )

        if not self.llm or not self.llm.enabled:
            return fallback

        sample = df.head(5).to_dict(orient="records")
        system = (
            "You are a tabular machine learning assistant. "
            "Return only JSON with keys: missing_strategy, feature_notes, model_hints."
        )
        user = f"""
Columns: {list(df.columns)}
Target: {target_col}
Dtypes: {df.dtypes.astype(str).to_dict()}
Missing values: {df.isna().sum().to_dict()}
Sample rows: {json.dumps(sample, ensure_ascii=False)}

Write a short practical plan for preprocessing and model selection for regression.
Keep it brief and actionable.
"""
        try:
            out = self.llm.ask_json(system, user)
            return DataPlan(
                missing_strategy=str(out.get("missing_strategy", fallback.missing_strategy)),
                feature_notes=list(out.get("feature_notes", fallback.feature_notes)),
                model_hints=list(out.get("model_hints", fallback.model_hints)),
            )
        except Exception:
            return fallback


class ModelAgent:
    def __init__(self, target_col: str, id_col: str, random_state: int = 42):
        self.target_col = target_col
        self.id_col = id_col
        self.random_state = random_state

    def _split_columns(self, df: pd.DataFrame):
        numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        categorical_cols = [c for c in df.columns if c not in numeric_cols]
        categorical_cols = [c for c in categorical_cols if c != self.id_col and c != "text_all"]
        return numeric_cols, categorical_cols

    def _ridge_pipeline(self, df: pd.DataFrame) -> Pipeline:
        numeric_cols, categorical_cols = self._split_columns(df)

        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ])

        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ])

        preprocessor = ColumnTransformer([
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ], remainder="drop", sparse_threshold=0.3)

        model = Ridge(alpha=2.0, random_state=self.random_state)
        return Pipeline([("prep", preprocessor), ("model", model)])

    def _hgb_pipeline(self, df: pd.DataFrame) -> Pipeline:
        numeric_cols, categorical_cols = self._split_columns(df)

        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])

        preprocessor = ColumnTransformer([
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ])

        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=6,
            max_iter=250,
            l2_regularization=0.1,
            random_state=self.random_state,
        )
        return Pipeline([("prep", preprocessor), ("model", model)])

    def _score_model(self, model, X, y):
        cv = KFold(n_splits=3, shuffle=True, random_state=self.random_state)

        if isinstance(model, CatBoostRegressor):
            cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
            scores = []

            for train_idx, val_idx in cv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model.fit(X_train, y_train, cat_features=cat_cols)
                preds = model.predict(X_val)

                mse = np.mean((y_val - preds) ** 2)
                scores.append(mse)

            return float(np.mean(scores))

        else:
            scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")
            return float((-scores).mean())

    def fit_select(self, train_df: pd.DataFrame):
        if self.target_col not in train_df.columns:
            raise ValueError(f"Missing target column: {self.target_col}")

        # 🔥 LOG TARGET
        #y = np.log1p(train_df[self.target_col].astype(float))
        y = train_df[self.target_col].astype(float)
        X_raw = train_df.drop(columns=[self.target_col])
        X = make_model_frame(X_raw, id_col=self.id_col, target_col=None)

        # ❗ убираем текст
        X = X.drop(columns=["text_all"], errors="ignore")

        # 🔥 CatBoost
        cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
        cat_model = CatBoostRegressor(
            iterations=1000,
            depth=6,
            learning_rate=0.05,
            loss_function='RMSE',
            verbose=False,
            random_state=self.random_state
        )

        candidates = {
            "ridge_ohe": self._ridge_pipeline(X),
            "hgb_dense": self._hgb_pipeline(X),
            "catboost": cat_model,
        }

        leaderboard = []
        best_name = None
        best_score = float("inf")
        best_model = None

        for name, model in candidates.items():
            mse = self._score_model(model, X, y)
            leaderboard.append({"model": name, "cv_mse": mse})

            if mse < best_score:
                best_score = mse
                best_name = name
                best_model = model

        if isinstance(best_model, CatBoostRegressor):
            best_model.fit(X, y, cat_features=cat_cols)
        else:
            best_model.fit(X, y)

        return best_model, pd.DataFrame(leaderboard), {
            "best_model": best_name,
            "best_cv_mse": best_score,
        }

    def fit_full_predict(self, model, train_df, test_df):
        # 🔥 LOG TARGET
        y_train = np.log1p(train_df[self.target_col].astype(float))

        X_train = make_model_frame(
            train_df.drop(columns=[self.target_col]),
            id_col=self.id_col,
            target_col=None
        )

        X_test = make_model_frame(
            test_df,
            id_col=self.id_col,
            target_col=None
        )

        X_train = X_train.drop(columns=["text_all"], errors="ignore")
        X_test = X_test.drop(columns=["text_all"], errors="ignore")

        if isinstance(model, CatBoostRegressor):
            cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
            model.fit(X_train, y_train, cat_features=cat_cols)
        else:
            model.fit(X_train, y_train)

        preds = model.predict(X_test)

        # 🔥 BACK TRANSFORM
        preds = np.expm1(preds)

        return np.asarray(preds, dtype=float)


class EvalAgent:
    def summarize(self, leaderboard: pd.DataFrame, metrics: dict) -> str:
        lines = []
        lines.append("# Experiment report")
        lines.append("")
        lines.append("## Leaderboard")
        for _, row in leaderboard.iterrows():
            lines.append(f"- {row['model']}: CV MSE = {row['cv_mse']:.6f}")
        lines.append("")
        lines.append("## Selected model")
        lines.append(f"- {metrics['best_model']}")
        lines.append(f"- best_cv_mse: {metrics['best_cv_mse']:.6f}")
        lines.append("")
        return "\n".join(lines)