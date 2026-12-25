# PEAK v2 — Risk-Aware Learning Rate Calibration for LoRA
G.Biesse · PLOUF · 25 December 2026

Open PEAK-v2.pdf or edit PEAK-v2.tex. The nine vector illustrations are included. Run all commands from this folder. Tectonic can rebuild the paper independently of Python.

## Reproduce the aggregate analysis

    python3 -m pip install -r requirements.txt
    python3 analysis.py
    python3 depth_fit.py
    python3 transfer.py
    python3 figures.py
    python3 extra.py
    python3 risk.py
    python3 riskplots.py
    tectonic -X compile PEAK-v2.tex

Tested with Python 3.12. Compare console results with results.txt and depth_results.txt. Small numerical differences can occur across platforms. The manuscript tables are typeset from the reported values. Regenerate figures after changing data and update the text and tables separately.

## Data

Campaign 2026-12-24_1352_mtp_train, initial cutoff 25 December at 18:15 local time, follow-up through 19:30.
sweep.csv holds 50 pre-export scores from the campaign logs. Rate is the peak learning rate. Cycles count eligible training examples. Gain, low, high are the change in first-position acceptance and conversation bootstrap bounds in percentage points. Successes and failures are gains within strata defined by the original sampled outcome. The 19 fit rows exclude both check runs and one late result. Another 28 rows cover smaller corpora.

forecast.json stores the selected rates and forecasts with outcomes added later. Its ic field uses the earlier 80-draw diagnostic. Table 3 uses 250 draws. The original French control summaries are 49-verif-r8.txt and 49-verif-r32.txt. Figure 3 uses the export values in these logs. The three historical replicate differences are recorded directly in analysis.py.

fit.py contains numerical routines. analysis.py refits the two response curves and checks the archived predictions. depth_fit.py checks the full observation list against depth.json and refits the retrospective size model. Figure 7 uses the archived size estimates. The uncertainty bands describe sensitivity under modeling assumptions.

This package supports reanalysis of aggregate results. It excludes private conversations, per-cycle data, model weights and training infrastructure. It cannot independently reproduce training or the family bootstrap. No throughput benchmark is included.

## Three-point diagnostic

Run transfer.py from this directory. It estimates the reference shapes from pre-control points only, then evaluates all four omissions at each of four smaller rank-8 sizes. The columns held and peak_micro use millionths. Errors are predictions minus observed gains in percentage points. height_only_error leaves the reference peak fixed and shifts only its height. An omitted grid point is not a prospective observation at the relocated peak. Table 8 pools interior points (100 and 300) separately from endpoints (40 and 600). None of these 16 rows represents a new training run. extra.py draws Figures 8 and 9 from the protocol and transfer results.

## Revision 2

The file measurements.csv contains the 50 original observations with timestamps and exported scores. Role fields with commas are quoted. The later runs are recorded separately in followup.csv and the two 49-tour01 logs. The original prediction note is excerpted in forecast6.md. The rank-8 midpoint was already available when this forecast was recorded. Neither later run enters the calibration or the simulations.

risk.py is a portable adaptation of the three supplied statistical scripts. It reads local CSV and JSON files instead of private campaign directories and produces risk-results.json. All nine result groups were checked against the supplied archive. The simulation comments and log output retain the original French terminology. The expected runtime is tens of seconds. riskplots.py draws Figures 4 and 5 from the two data-fig CSV files. The budget chart includes the quadratic series omitted in the original color chart. The figure-specific Monte Carlo draws for Figure 4 are separate from Table 4. SHA256SUMS covers the distributed files before regeneration.
