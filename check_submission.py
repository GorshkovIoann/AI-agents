from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def validate_submission(
    submission_path: str | Path,
    sample_path: str | Path,
    test_path: str | Path,
) -> int:
    submission_path = Path(submission_path)
    sample_path = Path(sample_path)
    test_path = Path(test_path)

    errors: list[str] = []

    if not submission_path.exists():
        errors.append(f"Submission file not found: {submission_path}")
        print_errors(errors)
        return 1

    if not sample_path.exists():
        errors.append(f"Sample submission file not found: {sample_path}")
        print_errors(errors)
        return 1

    if not test_path.exists():
        errors.append(f"Test file not found: {test_path}")
        print_errors(errors)
        return 1

    try:
        sub = pd.read_csv(submission_path)
    except Exception as e:
        errors.append(f"Could not read submission CSV: {e}")
        print_errors(errors)
        return 1

    try:
        sample = pd.read_csv(sample_path)
    except Exception as e:
        errors.append(f"Could not read sample submission CSV: {e}")
        print_errors(errors)
        return 1

    try:
        test = pd.read_csv(test_path)
    except Exception as e:
        errors.append(f"Could not read test CSV: {e}")
        print_errors(errors)
        return 1

    # 1) Column count and names must match sample submission exactly.
    if list(sub.columns) != list(sample.columns):
        errors.append(
            "Column mismatch with sample_submission.csv.\n"
            f"  sample: {list(sample.columns)}\n"
            f"  sub:    {list(sub.columns)}"
        )

    # 2) Row count must match test set.
    if len(sub) != len(test):
        errors.append(
            f"Row count mismatch: submission has {len(sub)} rows, test has {len(test)} rows"
        )

    # 3) No missing values.
    nan_counts = sub.isna().sum()
    nan_total = int(nan_counts.sum())
    if nan_total > 0:
        errors.append(
            "Submission contains NaN values:\n"
            + "\n".join(f"  {col}: {int(cnt)}" for col, cnt in nan_counts.items() if cnt > 0)
        )

    # 4) No infinite values in numeric columns.
    numeric_cols = sub.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        inf_mask = np.isinf(sub[numeric_cols].to_numpy())
        if inf_mask.any():
            errors.append("Submission contains infinite values in numeric columns")

    # 5) Prediction column should be the second column in this competition format.
    if len(sub.columns) >= 2:
        pred_col = sub.columns[1]
        if pred_col == sub.columns[0]:
            errors.append("Prediction column is the same as ID column, which is invalid")

        # Try to ensure prediction column is numeric.
        if not pd.api.types.is_numeric_dtype(sub[pred_col]):
            errors.append(f"Prediction column '{pred_col}' is not numeric")

    # 6) First column in submission should have same length and no duplicates issues are not fatal,
    # but we check for exact equality against sample if the sample has an id-like column.
    if len(sub.columns) == len(sample.columns) and len(sub.columns) >= 1:
        id_col = sub.columns[0]
        if not sub[id_col].equals(sample[id_col]):
            errors.append(
                f"First column '{id_col}' does not match sample_submission.csv exactly.\n"
                "This may be okay only if the competition explicitly allows different ID ordering,\n"
                "but in most Kaggle competitions the row order must match test/sample exactly."
            )

    if errors:
        print_errors(errors)
        return 1

    print("Submission file looks valid.")
    print(f"- path: {submission_path}")
    print(f"- rows: {len(sub)}")
    print(f"- columns: {list(sub.columns)}")
    print(f"- prediction column: {sub.columns[1] if len(sub.columns) > 1 else 'N/A'}")
    return 0


def print_errors(errors: list[str]) -> None:
    print("Submission validation failed:")
    for i, err in enumerate(errors, start=1):
        print(f"{i}. {err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Kaggle submission.csv format.")
    parser.add_argument("--submission", default="submission.csv", help="Path to submission.csv")
    parser.add_argument("--sample", default="sample_submission.csv", help="Path to sample_submission.csv")
    parser.add_argument("--test", default="test.csv", help="Path to test.csv")
    args = parser.parse_args()

    return validate_submission(args.submission, args.sample, args.test)


if __name__ == "__main__":
    sys.exit(main())
