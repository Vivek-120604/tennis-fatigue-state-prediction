# Golden Workflow — ATP Synthetic Fatigue Benchmark

---

## Data Sanity & Synthetic Nature

This dataset evaluates ML pipelines on a **synthetic target proxy** since genuine physiological ATP measurements are not public. The raw ATP match data has already undergone heavy preprocessing and imputation (e.g., zero missingness across 20k+ rows) to ensure participants can focus on modelling rather than scraping lower-tier missing data.

**Steps:**
1. Verify `series` values are exactly one of: Grand Slam, Masters, International Gold, International. Cross-check against `tournament_name` — Monte Carlo must be Masters, Wimbledon must be Grand Slam. Any mismatch indicates a data pipeline error.
2. Verify `surface` is consistent with `tournament_name` — Roland Garros must be Clay, Wimbledon must be Grass, US Open must be Hard.
3. Check `p1_first_serve_pct` is always in [0, 1]. Values outside this range indicate corrupted rows — drop them before training.
4. Profile `days_since_last_match` before engineering absence features. In this
   dataset version, train has median 3 days, 95th percentile 14, 99th percentile
   30, and no rows above 30. Avoid adding a `long_absence` flag unless non-zero
   support exists in the split being used.
5. Confirm `sets_played` is capped correctly — max 3 for non-Grand Slam, max 5 for Grand Slam. Values exceeding the format maximum are corrupt rows.
6. Quantify feature-target relationships rather than assuming domain folklore.
   For example, `retirement_or_walkover` is nearly flat across classes in this
   release and should be treated as a weak standalone signal.

**Rationale:** The synthetic target is heavily reliant on clean feature inputs. Corrupted values propagate directly into label noise, poisoning the training signal for the rarest and most weighted class (class 3).

## Validation Strategy

**Strategy:** Year-based temporal folds. Do NOT use random or stratified k-fold.

Fold structure:
- Fold 1: Train on 2005-2010, validate on 2011-2012
- Fold 2: Train on 2005-2012, validate on 2013-2014

**Rationale:** The test set covers 2015-2016. Using StratifiedKFold with random
shuffling allows future-year data to appear in training folds, leaking season-level
patterns and producing falsely optimistic CV scores. Year-based folds mirror the
actual deployment scenario: train on past seasons, generalise to next season.

**Why not more folds:** With only 10 training years, folds smaller than 2-year windows
produce validation sets too small to reliably estimate class-3 F1 (class 3 is 2.88% —
a 1-year validation window may have fewer than 50 class-3 examples).

**Track per-class F1 separately** — not just the weighted aggregate. A model scoring
0.75 weighted F1 while predicting zero class-3 examples is clinically useless.

---

## Preprocessing Plan

1. **Categorical handling:**
   - Pass `surface`, `round`, `series`, and `tournament_name` directly to the model as categorical features (CatBoost handles these natively).
   - `player1`, `player2`: build rolling features (see Iteration Plan). Drop raw strings.

2. **Missing value handling:**
   - All numeric nulls (if any exist): median imputation per column.


3. **Do not scale features** for CatBoost or tree-based models.

4. **Grand Slam flag**: create binary `is_grand_slam`. Best-of-5 format means duration
   interacts differently with fatigue — the single most important domain interaction.

5. **Evidence-first diagnostics**: log class frequencies and key feature quantiles
   from train each run to ensure modeling assumptions match the actual release.

---

## Baseline Model

**Model:** CatBoost multi-class classifier.

**Why CatBoost over LightGBM:**
- Native categorical handling — no manual encoding needed for tournament/surface/round.
- Ordered boosting reduces overfitting on time-based splits by construction.
- `class_weights` parameter directly accepts severity weights from the metric.
- Stronger defaults on ~20k row datasets without hypertuning.

**Starting config:**
```python
CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    loss_function='MultiClass',
    class_weights={0: 1.0, 1: 1.5, 2: 2.5, 3: 4.0},
    early_stopping_rounds=50,
    random_seed=42
)
```

**Expected baseline weighted F1:** Varies by implementation and feature set; report
temporal CV and per-class F1 from your own run instead of relying on a fixed band.

---

## Iteration Plan

**Iteration 1 — Player rolling features (highest expected gain):**
For each player, compute over their last 5 matches chronologically
(training data only — never bleed test-period matches into aggregates):
- `p1_rolling_first_serve_pct_5` — trailing mean of first serve %
- `p1_rolling_ue_5` — trailing mean of unforced errors
- `p1_rolling_duration_5` — trailing mean of match duration
- `p1_matches_in_tournament` — cumulative matches in current tournament

**Rationale:** Single-match stats are noisy. Trailing 5-match trends capture genuine
fatigue accumulation. This is the most important feature engineering step.

**Iteration 2 — Surface x Duration interaction:**
Create `duration_per_set = match_duration_mins / sets_played`. Clay baseline rallies
average 7+ shots; hard court averages 4-5. Duration without surface context is misleading.

**Iteration 3 — Opponent quality:**
- `ranking_gap = ranking_player1 - ranking_player2`

**Iteration 4 — Stacking:**
Logistic regression meta-model on OOF probability vectors from CatBoost + XGBoost.
Expected improvement: +0.02-0.04 weighted F1.

---

## Error Analysis

1. **Class 3 predicted as 0 (worst error, weight = 4.0):**
   Check `retirement_or_walkover == 0` rows — player finished but all stress signals
   were high. Review rolling feature coverage for these rows.

2. **Class 0 predicted as 2 or 3 (false alarms):**
   Check `p1_serve_points_total` — short matches have noisy ratios. Consider a
   `serve_sample_size_flag` for matches with fewer than 40 serve points.

3. **Surface-stratified confusion matrix:**
   Plot separately for Clay, Hard, Grass. Grass has fewest training examples and
   very different rally dynamics — examine underperformance separately.

4. **Year drift:**
   Plot per-class F1 by validation year. Significant drop from 2011-2012 to 2013-2014
   signals overfitting to early-year player patterns.

5. **Proxy realism check:**
   Compare the learned confusion profile against plausible tennis behavior
   (for example, class 3 rarity and sensitivity to long-duration matches), and
   document where behavior looks synthetic rather than physiological.

---

## Leaderboard Safety

- If public LB score exceeds temporal CV by more than 0.04, suspect test-period overfit.
- Audit feature pipeline — `fatigue_state` must not appear outside the target column.
- Use at most 2 final submissions: best CV model and best LB model.
- Verify class 3 is present in predictions. Zero class-3 predictions = zero F1 on the
  highest-weight class = severe score penalty.

---

## Submission Checks

1. Row count equals test.csv exactly (4,050 rows).
2. `match_id` matches test.csv — same IDs, no missing, no extras.
3. `fatigue_state` values are integers in {0, 1, 2, 3} — no floats, no NaNs.
4. Class 3 is present: `submission['fatigue_state'].value_counts()` must show class 3.
5. Run scorer locally first:
   `python3 score_submission.py --submission-path submission.csv --solution-path solution.csv`
6. Output is a single float between 0 and 1.
