from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .config import Config
from .llm import LLM
from .agents import DataAgent, ModelAgent, EvalAgent


class Orchestrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.llm = LLM(
            api_key=cfg.openrouter_api_key,
            base_url=cfg.openrouter_base_url,
            model=cfg.openrouter_model,
        )
        self.data_agent = DataAgent(self.llm)
        self.model_agent = ModelAgent(
            target_col=cfg.target_col,
            id_col=cfg.id_col,
            random_state=cfg.random_state,
        )
        self.eval_agent = EvalAgent()

    def _load(self):
        train_df = pd.read_csv(self.cfg.data_path)
        test_df = pd.read_csv(self.cfg.test_path)
        sample_sub = pd.read_csv(self.cfg.sample_submission_path)
        return train_df, test_df, sample_sub

    def run(self) -> dict:
        train_df, test_df, sample_sub = self._load()

        if self.cfg.target_col not in train_df.columns:
            raise ValueError(f"Target column '{self.cfg.target_col}' not found in train.csv")
        if self.cfg.id_col not in test_df.columns and self.cfg.id_col not in sample_sub.columns:
            raise ValueError(f"ID column '{self.cfg.id_col}' not found in test/sample submission")

        plan = self.data_agent.analyze(train_df, self.cfg.target_col)
        model, leaderboard, metrics = self.model_agent.fit_select(train_df)

        preds = self.model_agent.fit_full_predict(model, train_df, test_df)

        submission = sample_sub.copy()

        # Kaggle sample_submission can have arbitrary column names.
        # We keep the exact schema and fill the prediction column.
        if len(submission.columns) != 2:
            raise ValueError(
                f"Expected sample_submission to have exactly 2 columns, got: {list(submission.columns)}"
            )

        pred_col = submission.columns[1]
        submission[pred_col] = preds

        os.makedirs(self.cfg.artifacts_dir, exist_ok=True)
        submission.to_csv(self.cfg.submission_path, index=False)
        leaderboard.to_csv(Path(self.cfg.artifacts_dir) / "leaderboard.csv", index=False)

        report = self.eval_agent.summarize(leaderboard, metrics)
        with open(Path(self.cfg.artifacts_dir) / "report.md", "w", encoding="utf-8") as f:
            f.write("# Data plan\n\n")
            f.write(f"Missing strategy: {plan.missing_strategy}\n\n")
            f.write("## Feature notes\n")
            for note in plan.feature_notes:
                f.write(f"- {note}\n")
            f.write("\n## Model hints\n")
            for hint in plan.model_hints:
                f.write(f"- {hint}\n")
            f.write("\n")
            f.write(report)

        return {
            "plan": plan,
            "leaderboard": leaderboard,
            "metrics": metrics,
            "submission_path": self.cfg.submission_path,
            "report_path": str(Path(self.cfg.artifacts_dir) / "report.md"),
        }
