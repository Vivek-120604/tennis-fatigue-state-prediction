"""
score_submission.py
Deterministic scorer for Tennis Player Fatigue State prediction.
Metric: Severity-Weighted Macro F1

Usage:
    python3 score_submission.py --submission-path submission.csv --solution-path solution.csv
"""

import argparse, sys
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

REQUIRED_COLUMNS = ['match_id', 'fatigue_state']
# FIX 4: Always use all 4 classes explicitly — no dynamic "present classes" logic
ALL_CLASSES   = [0, 1, 2, 3]
CLASS_WEIGHTS = {0: 1.0, 1: 1.5, 2: 2.5, 3: 4.0}

def weighted_macro_f1(y_true, y_pred):
    """
    Severity-weighted macro F1.
    Always computed over all 4 classes regardless of what appears in y_true.
    Class weights: 0=1.0, 1=1.5, 2=2.5, 3=4.0
    """
    per_class_f1 = f1_score(y_true, y_pred, labels=ALL_CLASSES,
                             average=None, zero_division=0)
    weighted_sum = sum(CLASS_WEIGHTS[c] * per_class_f1[c] for c in ALL_CLASSES)
    weight_total = sum(CLASS_WEIGHTS[c] for c in ALL_CLASSES)
    return weighted_sum / weight_total

def validate(sub, sol, sub_path):
    for col in REQUIRED_COLUMNS:
        if col not in sub.columns:
            sys.exit(f"ERROR: Missing column '{col}' in {sub_path}")
    if len(sub) != len(sol):
        sys.exit(f"ERROR: Row count mismatch. Got {len(sub)}, expected {len(sol)}.")
    sol_ids = set(sol['match_id'].astype(str))
    sub_ids = set(sub['match_id'].astype(str))
    if missing := sol_ids - sub_ids:
        sys.exit(f"ERROR: Missing match_ids: {list(missing)[:5]}")
    if extra := sub_ids - sol_ids:
        sys.exit(f"ERROR: Unexpected match_ids: {list(extra)[:5]}")
    invalid = set(sub['fatigue_state'].unique()) - set(ALL_CLASSES)
    if invalid:
        sys.exit(f"ERROR: Invalid fatigue_state values: {invalid}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission-path', required=True)
    parser.add_argument('--solution-path',   required=True)
    args = parser.parse_args()

    try:    sub = pd.read_csv(args.submission_path)
    except: sys.exit(f"ERROR: Cannot read {args.submission_path}")
    try:    sol = pd.read_csv(args.solution_path)
    except: sys.exit(f"ERROR: Cannot read {args.solution_path}")

    validate(sub, sol, args.submission_path)

    sol = sol.sort_values('match_id').reset_index(drop=True)
    sub = sub.sort_values('match_id').reset_index(drop=True)

    score = weighted_macro_f1(
        sol['fatigue_state'].astype(int).values,
        sub['fatigue_state'].astype(int).values
    )
    print(round(score, 6))

if __name__ == '__main__':
    main()
