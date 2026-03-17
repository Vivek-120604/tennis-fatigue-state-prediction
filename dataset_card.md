# Dataset Card — ATP Tennis Match Fatigue Dataset

## Overview

This dataset contains match-level statistics for ATP singles matches played between 2005 and 2016. Each row represents one match from Player 1's perspective, capturing serve performance, rally quality proxies, and tournament context.

The prediction target `fatigue_state` is a 4-class synthetic label supplied with the benchmark. Because true physiological markers (GPS load, RPE testing) are not publicly available in this public ATP dataset, this challenge should be treated as a synthetic classification benchmark built on tennis match features, not as a validated medical fatigue ground truth.

## Source

ATP World Tour Tennis Data
https://datahub.io/core/atp-world-tour-tennis-data

Upstream source: https://github.com/serve-and-volley/atp-world-tour-tennis-data

## License

CC-BY-4.0

https://creativecommons.org/licenses/by/4.0/

## Features

| Column                   | Type  | Description                                                                 |
| ------------------------ | ----- | --------------------------------------------------------------------------- |
| `match_id`               | int   | Unique match identifier                                                     |
| `year`                   | int   | Year the match was played (2005–2016)                                       |
| `tournament_name`        | str   | ATP tournament name                                                         |
| `series`                 | str   | Correct ATP tier: Grand Slam / Masters / International Gold / International |
| `surface`                | str   | Court surface derived from tournament: Hard / Clay / Grass                  |
| `round`                  | str   | Tournament round: R128 → R64 → R32 → R16 → QF → SF → F                      |
| `month`                  | int   | Calendar month                                                              |
| `day`                    | int   | Calendar day                                                                |
| `player1`                | str   | Subject player (fatigue is predicted for this player)                       |
| `player2`                | str   | Opponent                                                                    |
| `ranking_player1`        | int   | ATP ranking of Player 1                                                     |
| `ranking_player2`        | int   | ATP ranking of Player 2                                                     |
| `match_duration_mins`    | int   | Total match duration in minutes                                             |
| `days_since_last_match`  | int   | Rest days between previous and current match                                |
| `p1_serve_points_total`  | int   | Total serve points played                                                   |
| `p1_first_serve_in`      | int   | First serves that landed in                                                 |
| `p1_first_serve_pct`     | float | First serve % = first_serve_in / serve_points_total                         |
| `p1_first_serve_won`     | int   | First serve points won                                                      |
| `p1_first_serve_won_pct` | float | % of first serve points won                                                 |
| `p1_second_serve_won`    | int   | Second serve points won                                                     |
| `p1_double_faults`       | int   | Double faults committed                                                     |
| `p1_aces`                | int   | Aces served                                                                 |
| `p1_winners`             | int   | Total winners hit                                                           |
| `p1_unforced_errors`     | int   | Total unforced errors                                                       |
| `p1_bp_faced`            | int   | Break points faced on serve                                                 |
| `p1_bp_saved`            | int   | Break points saved                                                          |
| `p1_bp_save_pct`         | float | BP save %                                                                   |
| `p1_net_points_total`    | int   | Net approaches made                                                         |
| `p1_net_points_won`      | int   | Net points won                                                              |
| `sets_played`            | int   | Sets played (capped at 3 for non-GS, 5 for Grand Slams)                     |
| `retirement_or_walkover` | int   | 1 = match ended abnormally, 0 = completed normally                          |
| `fatigue_state`          | int   | **Target** — see derivation below (train only)                              |

### Synthetic Target Notes

The exact target-generation recipe is not released in the data files. To avoid overclaiming, this card reports only observed properties from `train.csv` (n = 20,060):

**Observed class distribution in train.csv:**

- **0** (Fresh): 7,377 (36.77%)
- **1** (Mild Fatigue): 6,283 (31.32%)
- **2** (Significant Stress): 5,822 (29.02%)
- **3** (Critical Stress): 578 (2.88%)

**Observed target diagnostics:**

- Mean target value is 0.9801.
- `retirement_or_walkover` rate is near-uniform across classes (class 0: 0.0500, class 1: 0.0511, class 2: 0.0507, class 3: 0.0484), so this field is not a strong standalone separator for class 3 in this version.
- `days_since_last_match` is tightly concentrated (median 3, 95th percentile 14, 99th percentile 30) with 0 rows above 30 in train.

## Splitting & Leakage

**Time-based split:** Train = 2005-2014, Test = 2015-2016.
Models must generalise across seasons without access to future match data.

**Known leakage risks:**

- `retirement_or_walkover` is legitimately observable at match end before fatigue
  assessment and is available in test; in this dataset version it shows weak
  class separation and should not be overinterpreted.
- `match_duration_mins` is a strong predictor and is observable — not leakage.
- Player name aggregations must be computed on train-period data only.
- `days_since_last_match` is computed from current match date only — safe.
- Do NOT use stratified random CV — use year-based temporal folds to respect
  the season-to-season generalisation requirement.
