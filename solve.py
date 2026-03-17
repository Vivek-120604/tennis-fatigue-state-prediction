"""
solve.py — Baseline solver for Tennis Player Fatigue State Prediction
Model: CatBoost multi-class classifier
CV:    Year-based temporal folds (respects time structure)

Usage:
    python3 solve.py
Reads:  train.csv, test.csv
Writes: submission.csv
"""

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

# ── Config ─────────────────────────────────────────────────────────────────────
RANDOM_SEED   = 42
TARGET        = 'fatigue_state'
ID_COL        = 'match_id'
ALL_CLASSES   = [0, 1, 2, 3]
CLASS_WEIGHTS = {0: 1.0, 1: 1.5, 2: 2.5, 3: 4.0}
CAT_COLS      = ['surface', 'round', 'series', 'tournament_name', 'player1', 'player2']

# ── Load ───────────────────────────────────────────────────────────────────────
print("Loading data...")
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')
print(f"Train: {train.shape} | Test: {test.shape}")
print(f"Target distribution:\n{train[TARGET].value_counts().sort_index()}\n")

# Evidence-first dataset profile to keep assumptions aligned with this release.
q50, q95, q99 = train['days_since_last_match'].quantile([0.50, 0.95, 0.99]).tolist()
print(
    "days_since_last_match summary: "
    f"median={q50:.1f}, p95={q95:.1f}, p99={q99:.1f}, "
    f">30 count={(train['days_since_last_match'] > 30).sum()}"
)
print(
    "retirement_or_walkover by class:\n"
    f"{train.groupby(TARGET)['retirement_or_walkover'].mean().round(4)}\n"
)

# ── Features ───────────────────────────────────────────────────────────────────
DROP_COLS    = [ID_COL, TARGET]
FEATURE_COLS = [c for c in train.columns if c not in DROP_COLS]

X      = train[FEATURE_COLS].copy()
y      = train[TARGET].copy()
X_test = test[FEATURE_COLS].copy()

# Fill nulls in categorical cols
for col in CAT_COLS:
    X[col]      = X[col].fillna('Unknown')
    X_test[col] = X_test[col].fillna('Unknown')

# Impute with median
for col in ['p1_bp_save_pct']:
    median_val = X[col].median()
    X[col]      = X[col].fillna(median_val)
    X_test[col] = X_test[col].fillna(median_val)

# Grand Slam flag — best-of-5 vs best-of-3 is a key fatigue differentiator
X['is_grand_slam']      = (train['series'] == 'Grand Slam').astype(int)
X_test['is_grand_slam'] = (test['series']  == 'Grand Slam').astype(int)

# Duration per set — surface-adjusted load signal
X['duration_per_set']      = X['match_duration_mins'] / X['sets_played'].clip(lower=1)
X_test['duration_per_set'] = X_test['match_duration_mins'] / X_test['sets_played'].clip(lower=1)

# Long-absence proxy is only useful if at least one split contains positives.
has_long_absence = (train['days_since_last_match'] > 30).any() or (test['days_since_last_match'] > 30).any()
if has_long_absence:
    X['long_absence']      = (train['days_since_last_match'] > 30).astype(int)
    X_test['long_absence'] = (test['days_since_last_match']  > 30).astype(int)

# Update feature list after engineering
FEATURE_COLS = [c for c in X.columns]
cat_indices  = [FEATURE_COLS.index(c) for c in CAT_COLS if c in FEATURE_COLS]

# ── Metric ─────────────────────────────────────────────────────────────────────
def weighted_macro_f1(y_true, y_pred):
    per_class = f1_score(y_true, y_pred, labels=ALL_CLASSES,
                         average=None, zero_division=0)
    return sum(CLASS_WEIGHTS[c] * per_class[c] for c in ALL_CLASSES) / sum(CLASS_WEIGHTS.values())

# ── Year-based temporal CV ─────────────────────────────────────────────────────
years = train['year'].values
fold_definitions = [
    (years <= 2010, (years == 2011) | (years == 2012)),
    (years <= 2012, (years == 2013) | (years == 2014)),
]

print("Running year-based temporal CV...\n")
oof_preds  = np.full(len(X), -1, dtype=int)
test_probs = np.zeros((len(X_test), 4))
cv_scores  = []

for fold_i, (tr_mask, val_mask) in enumerate(fold_definitions):
    X_tr  = X[tr_mask];  y_tr  = y[tr_mask]
    X_val = X[val_mask]; y_val = y[val_mask]

    model = CatBoostClassifier(
        iterations            = 1000,
        learning_rate         = 0.05,
        depth                 = 6,
        loss_function         = 'MultiClass',
        eval_metric           = 'Accuracy',
        class_weights         = CLASS_WEIGHTS,
        cat_features          = cat_indices,
        random_seed           = RANDOM_SEED,
        early_stopping_rounds = 50,
        verbose               = 0
    )
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)

    val_pred             = model.predict(X_val).flatten().astype(int)
    oof_preds[val_mask]  = val_pred
    fold_score           = weighted_macro_f1(y_val.values, val_pred)
    cv_scores.append(fold_score)

    val_years = f"{'2011-12' if fold_i == 0 else '2013-14'}"
    print(f"  Fold {fold_i+1} (val {val_years}): weighted F1 = {fold_score:.4f}")

    test_probs += model.predict_proba(X_test)

print(f"\nMean temporal CV weighted F1: {np.mean(cv_scores):.4f}")

# OOF score on covered rows only
val_covered = oof_preds != -1
oof_score   = weighted_macro_f1(y[val_covered].values, oof_preds[val_covered])
print(f"OOF weighted F1:              {oof_score:.4f}")

# Per-class breakdown
labels    = {0: 'Fresh', 1: 'Mild', 2: 'Significant', 3: 'Critical'}
per_class = f1_score(y[val_covered].values, oof_preds[val_covered],
                     labels=ALL_CLASSES, average=None, zero_division=0)
print("\nPer-class F1 (OOF):")
for c in ALL_CLASSES:
    print(f"  Class {c} ({labels[c]:12s}): {per_class[c]:.4f}")

# ── Final predictions ──────────────────────────────────────────────────────────
avg_probs  = test_probs / len(fold_definitions)
test_preds = np.argmax(avg_probs, axis=1).astype(int)

print(f"\nTest prediction distribution:")
unique, counts = np.unique(test_preds, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Class {u} ({labels[u]:12s}): {c:4d} ({100*c/len(test_preds):.1f}%)")

# ── Write submission.csv ───────────────────────────────────────────────────────
submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_preds})
submission.to_csv('submission.csv', index=False)
print(f"\nsubmission.csv written — {len(submission)} rows.")
print("Score: python3 score_submission.py --submission-path submission.csv --solution-path solution.csv")
