# NIFTY 50 company-data CNN comparison: tested package

## Included data and measured results

- dataset_sorted.xlsx: your complete sorted workbook (846,404 rows, 13 columns),
  renamed from "dataset sorted.xlsx". Its contents are unchanged. It has no header
  row; comparison.py detects this and assigns the original NSE column names.
- nifty50_matched.csv: the 495 actual NIFTY 50 dates used as prediction targets.
- nifty50_matched.source.json: the original index retrieval provenance.
- verified_results/: completed comparison, graphs, metrics, exact selected groups,
  saved models, scalers, settings and execution log from the run performed here.
- comparison.py: the working script, with explanatory # comments in 14 sections.
- test_pipeline.py: six pipeline checks; all passed.

No additional source file download is needed for the bundled experiment.

## See the answer first

Open verified_results/analysis_report.md and comparison_summary.csv.
MAE_mean and RMSE_mean are errors in index points; lower is better.
Compare every model with Persistence, which predicts next Close = previous Close.
The plots are 01_error_comparison.png and 02_prediction_comparison.png.

The run compares All_50, Group_1_10 to Group_5_10, NIFTY_only, and Persistence.
Every CNN uses three seeds (42, 43, 44), with a maximum of 100 validation-stage
epochs and early stopping. Fresh models are refitted for the epoch count selected
by validation. The entire standard comparison ran once with these settings.

## Run it yourself

Extract the ZIP. Open a terminal in the extracted NIFTY50_Company_Comparison folder.
Use a short path on Windows, for example C:\nifty_compare.

    python -m pip install -r requirements.txt
    python -m unittest -v test_pipeline.py
    python comparison.py

The default command creates comparison_results/ and comparison_results.zip.
The included verified_results/ folder preserves the completed reference run.
For another run, use a fresh output folder:

    python comparison.py --output another_run

For a faster one-seed check:

    python comparison.py --seeds 42 --epochs 20 --output quick_check

Python 3.12 on Linux with TensorFlow CPU 2.22.0 was used here. See
verified_results/tested_environment.json for the exact installed versions.
The main dependency ranges support compatible installations; another platform
or library version can produce different training results. Optional exact
reference dependencies are in requirements-tested-linux.txt.

## What the program does

Inputs are the previous 20 trading days of company Open, High, Low and Close.
The output is the next observed trading day's NIFTY Close, in index points.
All_50 receives 20 x 200 numbers; each ten-company group receives 20 x 40.
Company-only models do not receive NIFTY OHLC as input. Historical NIFTY Close
provides their supervised training targets. NIFTY_only is a separate comparator
with 20 x 4 index inputs, retrained under this experiment's protocol.

The CNN uses Conv1D(16,3), Conv1D(8,3), GlobalAveragePooling1D, Dense(8), Dense(1).
It predicts a scaled Close directly. This differs from the earlier residual
NIFTY-only model; metrics from the earlier ZIP must not be mixed into this run.
Adam learning rate is 0.001, loss is MSE, batches contain 32 examples, and order
is preserved. Explicit small TensorFlow data thread pools allow repeated fits
without creating a large worker pool for every fit or prediction.

## Company selection and groups

Default selection ranks EQ companies by mean TOTTRDVAL using INITIAL FITTING
dates only, with at least 95% valid OHLC coverage in that prefix. It retains 50.
These are liquid stocks from your dataset; they are not a certified historical
NIFTY 50 constituent list. Actual index membership changes over time.

company_groups.csv and groups.json record the exact selected names. A fixed
group seed of 42 splits the 50 names into five disjoint random groups of ten.
No group is selected or optimised using test performance.

To use your own fixed set, put exactly 50 distinct dataset SYMBOL values in
companies_50.txt, one per line. The .example file explains the format. Verify
historical membership and any symbol aliases separately.

## Chronological evaluation and missing observations

The first 80% of master dates form development; the last 20% form held-out test.
Within development, the first 80% form initial fitting and the rest validation.
With 495 dates, this gives 316 initial fitting records, 80 validation targets,
and 99 test targets, before 20-day warmup and any missing-window exclusions.

Company selection uses only initial fitting data. Validation scalers are also
fit only on the initial prefix. After validation chooses epochs, a fresh model
and scaler fit all development data. Test values do not fit scalers or weights.

Missing or invalid company OHLC is forward-filled for up to five observations,
using only past values. Longer gaps remain missing. Any input window still
missing data is excluded for EVERY model, including the baseline. No index
target is filled. The audit files record the retained/excluded dates and counts.

This is rolling one-day-ahead evaluation: earlier observed test days can enter
the history of later forecasts, without retraining. It is not a multi-month
forecast made from one starting date.

## Interpret results carefully

The report distinguishes a company model chosen by validation MAE from the
lowest observed test MAE. The latter is descriptive; choosing groups on a test
holdout and then claiming an unbiased result would introduce selection bias.
Seed SD reflects training variation, not a confidence interval.

All models use the same layer settings and target dates, but more input channels
mean more weights. Parameter counts are reported, so company-count differences
cannot be separated perfectly from model capacity. Lower error alone does not
establish profitability. Raw OHLC can contain stock split or demerger effects.
Historical membership, corporate actions, longer history and walk-forward
evaluation need further work for stronger conclusions.

## Reading the code comments

Lines starting with # explain the code and are ignored by Python. Read section
14, main(), for the full workflow, then refer to the numbered helper sections.
Comments explain date handling, company selection, windows, scaling, CNN layers,
validation, fitting, prediction and the saved outputs.

Official index source: https://www.niftyindices.com/reports/historical-data
