#!/usr/bin/env python3
"""Compare company-only CNNs with NIFTY-only and persistence forecasts."""
# HOW TO READ THIS FILE
# Lines starting with # explain the code; Python does not execute them.
# Read section 14, main(), to see the workflow, then refer to each helper section.
# The task is to predict the next observed trading day, not necessarily tomorrow.
#
# LIBRARIES: pandas handles tables, numpy handles arrays, StandardScaler rescales values.
# TensorFlow is imported later, only when training is requested.
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# FEATURE ORDER: Open, High, Low, Close. CLOSE therefore has zero-based index 3.
# Raw company prices are used; this script does not adjust stock splits or symbol changes.
OHLC = ["OPEN", "HIGH", "LOW", "CLOSE"]
# The supplied sorted workbook has no header row. These are the original
# 13 NSE columns, in their existing order; assigning them retains its first row.
ORIGINAL_HEADERS = ["SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE", "LAST",
                    "PREVCLOSE", "TOTTRDQTY", "TOTTRDVAL", "TIMESTAMP",
                    "TOTALTRADES", "ISIN"]
SOURCE = "https://www.niftyindices.com/reports/historical-data"
ENDPOINT = "https://www.niftyindices.com/BackPage/getHistoricaldatatabletoString"


# ============================================================================
# 1. SAVE SETTINGS AND AUDIT INFORMATION
# ============================================================================
# JSON stores named values, such as dates, company groups and model settings.
# These files make it possible to see how a result was produced.
def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


# ============================================================================
# 2. SAVE TABLES WITH DD/MM/YYYY DATES
# ============================================================================
# A DataFrame is a table. CSV saves that table as a text file.
# index=False avoids adding an unwanted row-number column.
def save_csv(frame, path, **kwargs):
    frame.to_csv(path, index=False, date_format="%d/%m/%Y", **kwargs)


# ============================================================================
# 3. RECOGNISE AND STANDARDISE DATES
# ============================================================================
# Excel may store a date as a number; text may use DD/MM/YYYY or YYYY-MM-DD.
# Convert each supported format to a real date before sorting or matching.
# normalize() removes the time-of-day component; it does not change the day.
def dates(values):
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="raise").dt.normalize()
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="D", origin="1899-12-30").dt.normalize()
    text = s.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out.loc[iso] = pd.to_datetime(text.loc[iso], errors="raise")
    out.loc[~iso] = pd.to_datetime(text.loc[~iso], dayfirst=True, errors="raise")
    return out.dt.normalize()


# ============================================================================
# 4. READ AND CHECK THE COMPANY DATA
# ============================================================================
# Accept the sorted Excel file, ordinary CSV, or the original ARFF-style text.
# In the original file, @ATTRIBUTE declares columns and @DATA starts the rows.
# Each retained row must identify one company on one trading date.
def load_stocks(path):
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        # Check the first row before deciding whether it contains column names.
        # header=None is essential for the supplied headerless workbook: otherwise
        # pandas would mistake its first trading record for column names.
        first = pd.read_excel(path, engine="openpyxl", header=None, nrows=1)
        labels = first.iloc[0].astype(str).str.strip().str.upper().tolist()
        if any(c in labels for c in ["SYMBOL", "COMPANY", "COMPANY_NAME"]) and ("TIMESTAMP" in labels or "DATE" in labels):
            df = pd.read_excel(path, engine="openpyxl")
        elif len(labels) == len(ORIGINAL_HEADERS):
            df = pd.read_excel(path, engine="openpyxl", header=None,
                               names=ORIGINAL_HEADERS)
        else:
            raise ValueError("Excel needs recognised headers or the original 13 NSE columns.")
    else:
        names, data_line = [], None
        with path.open(encoding="utf-8-sig") as f:
            for i, line in enumerate(f):
                clean = line.strip()
                if clean.lower().startswith("@attribute"):
                    names.append(clean.split()[1].strip("'\""))
                if clean.lower() == "@data":
                    data_line = i + 1
                    break
                if i > 200:
                    break
        if data_line is not None:
            df = pd.read_csv(path, names=names, skiprows=data_line, na_values=["?"])
        else:
            df = pd.read_csv(path, na_values=["?"])
    df.columns = [str(c).strip().upper() for c in df.columns]
    df = df.rename(columns={"DATE": "TIMESTAMP", "COMPANY": "SYMBOL",
                            "COMPANY_NAME": "SYMBOL"})
    required = {"SYMBOL", "TIMESTAMP", *OHLC}
    if not required.issubset(df.columns):
        raise ValueError("Required stock columns: SYMBOL, TIMESTAMP/DATE, OPEN, HIGH, LOW, CLOSE.")
    df["DATE"] = dates(df.TIMESTAMP)
    df["SYMBOL"] = df.SYMBOL.astype(str).str.strip().str.upper()
    # EQ identifies ordinary equity-series records. Do not mix multiple trading series.
    if "SERIES" in df:
        df = df.loc[df.SERIES.astype(str).str.strip().str.upper().eq("EQ")].copy()
    if df.empty:
        raise ValueError("No EQ equity records found.")
    # A company/date pair should occur once. Stop on duplicates instead of averaging them.
    if df.duplicated(["DATE", "SYMBOL"]).any():
        raise ValueError("Duplicate company/date records. Resolve these instead of averaging them.")
    for c in OHLC + [c for c in ["TOTTRDVAL", "TOTTRDQTY"] if c in df]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False),
                              errors="coerce")
    # Check for positive finite prices and sensible daily high/low bounds.
    # Invalid prices become missing values and are counted in the audit.
    valid = np.isfinite(df[OHLC]).all(axis=1) & df[OHLC].gt(0).all(axis=1)
    valid &= df.HIGH.ge(df[["OPEN", "CLOSE", "LOW"]].max(axis=1))
    valid &= df.LOW.le(df[["OPEN", "CLOSE", "HIGH"]].min(axis=1))
    invalid_count = int((~valid).sum())
    df.loc[~valid, OHLC] = np.nan
    return df.sort_values(["DATE", "SYMBOL"]), invalid_count


# ============================================================================
# 5. READ THE NIFTY 50 ANSWERS
# ============================================================================
# The real NIFTY Close is the answer that the company models learn to predict.
# The separate NIFTY-only comparator also uses the index OHLC as its inputs.
# Company-only CNNs never receive NIFTY OHLC as input.
def load_index(path):
    df = pd.read_csv(path)
    df.columns = [str(c).strip().upper() for c in df.columns]
    df = df.rename(columns={"TIMESTAMP": "DATE"})
    if not {"DATE", *OHLC}.issubset(df.columns):
        raise ValueError("Index CSV needs Date, Open, High, Low, Close.")
    df["DATE"] = dates(df.DATE)
    if df.DATE.duplicated().any():
        raise ValueError("Duplicate NIFTY dates.")
    for c in OHLC:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if not np.isfinite(df[OHLC]).all().all() or not df[OHLC].gt(0).all().all():
        raise ValueError("Index CSV has invalid values.")
    return df.sort_values("DATE").set_index("DATE")


# ============================================================================
# 6. DOWNLOAD NIFTY DATA IF THE LOCAL CSV IS ABSENT
# ============================================================================
# Use the official NSE Indices endpoint, requesting no more than a year at once.
# Save raw responses and request details so the source can be checked.
# If the provider blocks requests, reuse nifty50_matched.csv from the earlier ZIP.
def download_index(reference_dates, path):
    import requests
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0",
                            "Referer": SOURCE, "Content-Type": "application/json"})
    session.get(SOURCE, timeout=30).raise_for_status()
    raw_dir = path.parent / "source_responses"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, provenance = [], []
    start, last = reference_dates.min(), reference_dates.max()
    # Split the full date span into requests of at most 365 calendar days.
    while start <= last:
        end = min(start + timedelta(days=364), last)
        payload = {"cinfo": json.dumps({"name": "NIFTY 50", "indexName": "NIFTY 50",
                   "startDate": start.strftime("%d-%b-%Y"),
                   "endDate": end.strftime("%d-%b-%Y")})}
        for attempt in range(3):
            try:
                response = session.post(ENDPOINT, json=payload, timeout=45)
                response.raise_for_status()
                result = response.json()
                for _ in range(4):
                    if isinstance(result, dict) and "d" in result:
                        result = result["d"]
                    elif isinstance(result, str):
                        result = json.loads(result)
                    else:
                        break
                if not isinstance(result, list) or not result:
                    raise ValueError("NSE returned no usable records.")
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise RuntimeError("NSE retrieval failed. Copy nifty50_matched.csv "
                                       "from the earlier ZIP and rerun.") from None
                time.sleep(1 + attempt)
        raw_name = "nse_" + start.strftime("%Y%m%d") + "_" + end.strftime("%Y%m%d") + ".json"
        (raw_dir / raw_name).write_bytes(response.content)
        provenance.append({"payload": payload, "raw_file": raw_name,
                           "sha256": hashlib.sha256(response.content).hexdigest()})
        rows.extend(result)
        start = end + timedelta(days=1)
    raw = pd.DataFrame(rows)
    if "INDEX_NAME" not in raw or not raw.INDEX_NAME.str.strip().eq("NIFTY 50").all():
        raise ValueError("Unexpected index in the NSE response.")
    raw["Date"] = pd.to_datetime(raw.HistoricalDate, format="%d %b %Y", errors="raise")
    out = raw[["Date", *OHLC]].copy()
    out.columns = ["Date", "Open", "High", "Low", "Close"]
    if out.Date.duplicated().any():
        raise ValueError("Duplicate provider dates.")
    # Keep only dates present in the company dataset; do not invent missing index targets.
    out = out.loc[out.Date.isin(reference_dates)].sort_values("Date")
    if len(reference_dates.difference(pd.DatetimeIndex(out.Date))):
        raise ValueError("NSE did not supply all reference dates; no target filling is allowed.")
    save_csv(out, path)
    write_json(path.with_suffix(".source.json"),
               {"provider": "NSE Indices", "page": SOURCE, "endpoint": ENDPOINT,
                "requests": provenance, "records": len(out)})


# ============================================================================
# 7. MAKE THE ALL-50 PANEL AND FIVE GROUPS OF TEN
# ============================================================================
# Start with exactly 50 distinct companies. Shuffle their names using a fixed seed.
# Split that shuffled list into five non-overlapping groups, each with ten names.
# The seed makes the same input list produce the same five groups on another run.
# The groups are not selected by looking for the lowest test error.
def make_groups(symbols, seed):
    if len(symbols) != 50 or len(set(symbols)) != 50:
        raise ValueError("Exactly 50 distinct companies are required.")
    order = np.random.default_rng(seed).permutation(sorted(symbols)).tolist()
    return {"All_50": sorted(symbols),
            **{f"Group_{i+1}_10": sorted(order[i*10:(i+1)*10]) for i in range(5)}}


# ============================================================================
# 8. TURN DAILY ROWS INTO HISTORY WINDOWS
# ============================================================================
# lookback=20 means each input contains the previous 20 trading observations.
# If target row i is 20, values[0:20] includes rows 0 to 19, excluding row 20.
# Return the windows and their target-row positions so inputs and answers align.
def windows(values, lookback):
    # The first 20 records are history only; the first target is record number 21.
    target = np.arange(lookback, len(values))
    x = np.stack([values[i-lookback:i] for i in target])
    return x.astype("float32"), target


# ============================================================================
# 9. MEASURE PREDICTION ERRORS
# ============================================================================
# MAE: average absolute distance between predicted and actual Close, in points.
# RMSE: square root of average squared errors; larger misses count more.
# Lower MAE/RMSE is better. Direction_percent is a separate up/down/no-change measure.
# Direction match is not the percentage accuracy of a numerical closing forecast.
def metrics(actual, predicted, previous):
    error = predicted - actual
    return {"MAE": float(np.mean(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "Direction_percent": float(100 * np.mean(
                np.sign(predicted-previous) == np.sign(actual-previous)))}


# ============================================================================
# 10. ALIGN DATES, SELECT COMPANIES AND AUDIT THE SPLITS
# ============================================================================
# This stage prepares identical target dates for every comparison model.
# It uses earlier information for selection and records any excluded windows.
# It does not train a CNN. --prepare-only stops after this preparation stage.
def prepare(args, out):
    stocks, invalid = load_stocks(args.stocks)
    reference = pd.DatetimeIndex(sorted(stocks.DATE.unique()))
    if not args.index.exists():
        download_index(reference, args.index)
    index = load_index(args.index)
    missing = reference.difference(index.index)
    if len(missing):
        raise ValueError(f"{len(missing)} stock dates lack NIFTY targets; inspect your index CSV.")
    index = index.reindex(reference)
    # CHRONOLOGICAL SPLIT: earliest 80% is development; latest 20% is held-out test.
    # Within development, earliest 80% is initial fitting; the rest is validation.
    # With 495 dates: 396 development, 316 initial fitting, 80 validation, 99 test.
    # Lookback warmup and missing-history exclusions reduce the usable example counts.
    n, train_end = len(index), int(len(index)*0.8)
    fit_end = int(train_end*0.8)
    if fit_end < args.lookback + 60 or n-train_end < 20:
        raise ValueError("Insufficient history for chronological validation and testing.")
    # Choose stocks using INITIAL FITTING dates only, without inspecting validation or test.
    fitting_dates = index.index[:fit_end]
    fitting = stocks.loc[stocks.DATE.isin(fitting_dates)]
    coverage = fitting.groupby("SYMBOL")[OHLC].count().min(axis=1) / len(fitting_dates)
    # Use an explicit companies_50.txt if supplied. Otherwise rank stocks by trading value.
    # The automatic panel is not a verified historical list of NIFTY 50 constituents.
    if args.companies.exists():
        symbols = [s.strip().upper() for s in args.companies.read_text().splitlines()
                   if s.strip() and not s.lstrip().startswith("#")]
        method = "User supplied fixed list; constituent membership is not verified by this script."
    else:
        if "TOTTRDVAL" not in fitting:
            raise ValueError("Supply companies_50.txt when TOTTRDVAL is unavailable.")
        # Require valid OHLC on at least 95% of initial fitting dates.
        # Then choose 50 by mean TOTTRDVAL, which is trading value, not company valuation.
        eligible = coverage[coverage >= 0.95].index
        rank = fitting.loc[fitting.SYMBOL.isin(eligible)].groupby("SYMBOL").TOTTRDVAL.mean()
        rank = rank[np.isfinite(rank) & rank.gt(0)].sort_values(ascending=False, kind="stable")
        symbols = rank.head(50).index.tolist()
        method = "Top 50 mean TOTTRDVAL in INITIAL FITTING period, >=95% valid OHLC coverage."
    groups = make_groups(symbols, args.group_seed)
    absent = sorted(set(symbols) - set(stocks.SYMBOL))
    if absent:
        raise ValueError("Symbols absent from dataset: " + ", ".join(absent))
    chosen = stocks.loc[stocks.SYMBOL.isin(symbols)]
    # Pivot makes one row per date and separate OHLC columns for each company.
    # Reindex puts every company onto the same NIFTY target-date calendar.
    panel = chosen.pivot(index="DATE", columns="SYMBOL", values=OHLC).reindex(index.index)
    panel = panel.reindex(columns=pd.MultiIndex.from_product([OHLC, sorted(symbols)]))
    missing_before = int(panel.isna().sum().sum())
    # Past-only, bounded forward fill; never backfill and never interpolate.
    # Fill up to five missing observations using the last available PAST value.
    # Long gaps or missing first values remain missing. Such prices are carried forward,
    # not newly observed trades; the audit records missingness and exclusions.
    panel = panel.ffill(limit=5)
    raw_windows, target = windows(panel.to_numpy(), args.lookback)
    # Require complete history across all 50 companies for a retained input window.
    # Use this SAME retained-date mask for all groups and both comparator methods.
    usable = np.isfinite(raw_windows).all(axis=(1, 2))
    eligible_targets = target[usable]
    if (eligible_targets < fit_end).sum() < 50:
        raise ValueError("Too few complete fitting windows across the fixed 50-company panel.")
    if ((eligible_targets >= fit_end) & (eligible_targets < train_end)).sum() < 20:
        raise ValueError("Too few complete validation windows.")
    if (eligible_targets >= train_end).sum() < 20:
        raise ValueError("Too few common test windows. Inspect missing records.")
    group_rows = [{"Model": name, "Symbol": symbol} for name, members in groups.items()
                  for symbol in members]
    save_csv(pd.DataFrame(group_rows), out / "company_groups.csv")
    save_csv(pd.DataFrame({"Date": index.index[target],
                          "Usable_for_every_model": usable}), out / "window_audit.csv")
    split = {"date_count": n, "first_date": str(index.index[0].date()),
             "last_date": str(index.index[-1].date()),
             "development_records": train_end, "initial_fitting_records": fit_end,
             "validation_start": str(index.index[fit_end].date()),
             "test_start": str(index.index[train_end].date()),
             "usable_fit_targets": int((eligible_targets < fit_end).sum()),
             "usable_validation_targets": int(((eligible_targets >= fit_end) &
                                                (eligible_targets < train_end)).sum()),
             "usable_test_targets": int((eligible_targets >= train_end).sum()),
             "excluded_windows": int((~usable).sum()), "invalid_stock_rows": invalid,
             "missing_selected_OHLC_cells_before_fill": missing_before,
             "selection": method, "group_seed": args.group_seed,
             "price_adjustment": "Raw OHLC; corporate actions and symbol changes need a separate audit.",
             "membership": "50-stock exploratory panel; historical NIFTY membership not certified.",
             "lookback": args.lookback}
    write_json(out / "data_audit.json", split)
    write_json(out / "groups.json", groups)
    return index, panel, groups, eligible_targets, fit_end, train_end, split


# ============================================================================
# 11. DEFINE THE 1D CNN
# ============================================================================
# The first input dimension is time. The second contains the numerical features.
# All-50 uses 20 x 200 values: 50 companies times four OHLC values each day.
# A ten-company group uses 20 x 40; the NIFTY-only comparator uses 20 x 4.
# No RGB conversion is needed. The network outputs one scaled closing value.
# More input channels create more weights, even with the same layer settings.
def build_model(tf, lookback, channels, seed):
    tf.keras.utils.set_random_seed(seed)
    # Company models have ONLY company OHLC inputs; NIFTY is the training target.
    return tf.keras.Sequential([
        # INPUT: a table of previous days x numerical channels.
        tf.keras.Input(shape=(lookback, channels)),
        # CONVOLUTION 1: sixteen learned filters scan overlapping groups of three days.
        # ReLU keeps positive activations and replaces negative activations with zero.
        tf.keras.layers.Conv1D(16, 3, activation="relu"),
        # CONVOLUTION 2: eight filters combine patterns from the first convolution.
        tf.keras.layers.Conv1D(8, 3, activation="relu"),
        # POOLING: average each learned feature across its remaining time positions.
        tf.keras.layers.GlobalAveragePooling1D(),
        # DENSE: combine the eight pooled features into another learned summary.
        tf.keras.layers.Dense(8, activation="relu"),
        # OUTPUT: one numerical prediction. Its units are restored after prediction.
        # Unlike the earlier residual CNN, this model directly predicts scaled Close.
        tf.keras.layers.Dense(1)
    ])


# ============================================================================
# 12. TRAIN AND EVALUATE ONE MODEL FOR ONE SEED
# ============================================================================
# A seed controls random initial weights. Repeat seeds to measure training variability.
# Stage A: fit on the initial prefix and use validation to choose the epoch count.
# Stage B: build a fresh model and refit on all development data for that count.
# Stage C: predict the held-out test targets, undo scaling, and save the model.
def train_one(tf, values, close, target, fit_end, train_end, args, seed, folder):
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # Boolean masks identify fitting, validation and test targets by their date positions.
    fit_mask = target < fit_end
    val_mask = (target >= fit_end) & (target < train_end)
    test_mask = target >= train_end
    # SCALING: estimate each feature mean and standard deviation from rows before end.
    # Scaled value = (original value - training mean) / training standard deviation.
    # Inputs and target use separate scalers. Later rows are transformed, never fitted.
    def transform(end):
        xs = StandardScaler().fit(values[:end])
        ys = StandardScaler().fit(close[:end, None])
        x, all_targets = windows(xs.transform(values), args.lookback)
        # Same target positions for every model, established before fitting.
        # Match retained target positions to window positions; the first window targets row 20.
        x = x[target - args.lookback]
        y = ys.transform(close[:, None])[target]
        if not np.isfinite(x).all():
            raise ValueError("A retained input window contains missing values.")
        return xs, ys, x, y
    # Create a fresh network. Adam updates its weights to reduce mean squared error.
    # clipnorm limits the gradient size to reduce unusually large updates.
    def make(seed_value):
        tf.keras.backend.clear_session()
        m = build_model(tf, args.lookback, values.shape[1], seed_value)
        m.compile(optimizer=tf.keras.optimizers.Adam(0.001, clipnorm=1.0), loss="mse")
        return m
    # Explicit ordered batches keep TensorFlow's worker count small, including
    # during repeated model fits. This avoids creating a large private thread pool
    # for each NumPy-array fit/predict call on machines with many reported CPUs.
    def batches(x_values, y_values=None):
        data = x_values if y_values is None else (x_values, y_values)
        ds = tf.data.Dataset.from_tensor_slices(data).batch(32)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        options.threading.max_intra_op_parallelism = 1
        options.experimental_deterministic = True
        return ds.with_options(options)
    # STAGE A: fit scalers using only the initial fitting prefix.
    _, ys_selection, x, y = transform(fit_end)
    selection = make(seed)
    # An epoch is one pass through the fitting examples.
    # Stop after ten epochs without a better validation loss; keep the best weights.
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                           restore_best_weights=True)
    # Learn weights from fitting examples. Validation checks progress without updating weights.
    # shuffle=False preserves the order of the training examples.
    history = selection.fit(batches(x[fit_mask], y[fit_mask]),
                            validation_data=batches(x[val_mask], y[val_mask]),
                            epochs=args.epochs, shuffle=False,
                            callbacks=[stop], verbose=0)
    # Choose the epoch with the smallest validation loss; do not use test errors to choose it.
    best = int(np.argmin(history.history["val_loss"]) + 1)
    val_pred = ys_selection.inverse_transform(
        selection.predict(batches(x[val_mask]), verbose=0)).ravel()
    validation_mae = float(np.mean(np.abs(val_pred-close[target[val_mask]])))
    pd.DataFrame(history.history).to_csv(folder / "training_history.csv", index=False)
    del selection
    # STAGE B: selection is finished, so refit scalers on ALL development rows.
    # The final test period is still excluded from scaler fitting and network training.
    xs, ys, x, y = transform(train_end)
    model = make(seed)
    # Refit the fresh network using development examples for the selected epoch count.
    model.fit(batches(x[target < train_end], y[target < train_end]),
              epochs=best, shuffle=False, verbose=0)
    # STAGE C: predict test examples once and convert scaled outputs to index points.
    # Each input ends before its own target. Later test forecasts may use earlier
    # observed test days, without retraining the network on them.
    predicted = ys.inverse_transform(model.predict(batches(x[test_mask]), verbose=0)).ravel()
    parameter_count = model.count_params()
    # Save trained weights plus the model architecture. Keep scalers and feature order too:
    # future inputs must use the same transformation and column ordering.
    model.save(folder / "model.keras")
    np.savez(folder / "scalers.npz", x_mean=xs.mean_, x_scale=xs.scale_,
             y_mean=ys.mean_, y_scale=ys.scale_)
    write_json(folder / "settings.json",
               {"seed": seed, "selected_epochs": best, "lookback": args.lookback,
                "channels": int(values.shape[1]), "parameters": int(parameter_count)})
    return predicted, {"Selected_epochs": best, "Parameters": parameter_count,
                       "Validation_MAE": validation_mae,
                       "Seconds": time.perf_counter()-start}


# ============================================================================
# 13. WRITE THE COMPARISON TABLES, GRAPHS AND ANALYSIS
# ============================================================================
# Summarise errors across seeds and compare them with the previous-close baseline.
# Keep errors of individual seed runs separate from errors of their mean prediction.
# The report describes measured results; a small error does not establish profit.
def report_and_plots(out, rows, predictions, test_dates, actual, previous, audit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "metrics_by_seed.csv", index=False)
    # For each model, report average error and standard deviation across random seeds.
    # This SD describes training variation; it is not a confidence interval.
    summary = scores.groupby("Model", sort=False).agg(
        MAE_mean=("MAE", "mean"), MAE_SD=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_SD=("RMSE", "std"),
        Direction_mean=("Direction_percent", "mean"),
        Validation_MAE_mean=("Validation_MAE", "mean"),
        Parameters=("Parameters", "first"), Seconds_mean=("Seconds", "mean"))
    summary[["MAE_SD", "RMSE_SD"]] = summary[["MAE_SD", "RMSE_SD"]].fillna(0)
    summary.to_csv(out / "comparison_summary.csv")
    output = pd.DataFrame({"Date": test_dates, "Actual_Close": actual,
                           "Previous_Close": previous})
    ensemble_rows = []
    # Also average predictions across seeds. The error of an average prediction is
    # different from the average error of separate runs; save it in a separate table.
    for name, arrays in predictions.items():
        ensemble = np.mean(arrays, axis=0)
        output[name + "_seed_mean"] = ensemble
        ensemble_rows.append({"Model": name, **metrics(actual, ensemble, previous)})
    save_csv(output, out / "test_predictions.csv")
    pd.DataFrame(ensemble_rows).to_csv(out / "seed_ensemble_metrics.csv", index=False)
    plot = summary.sort_values("MAE_mean")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(plot.index, plot.MAE_mean, xerr=plot.MAE_SD, color="#1762c4", capsize=3)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute error (index points); whiskers = SD across seeds")
    ax.set_title("Same held-out dates: company CNNs versus baselines")
    fig.tight_layout()
    fig.savefig(out / "01_error_comparison.png", dpi=180)
    plt.close(fig)
    names = list(predictions)
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        ax.plot(test_dates, actual, label="Actual", color="#15365c", lw=1.5)
        ax.plot(test_dates, np.mean(predictions[name], axis=0),
                label="Prediction (mean across seeds)", color="#1762c4", lw=1)
        ax.plot(test_dates, previous, label="Previous close", color="#e58b2d",
                lw=0.8, linestyle="--")
        ax.set_title(name)
        ax.grid(alpha=0.2)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
        ax.tick_params(axis="x", rotation=25)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.supylabel("NIFTY 50 closing value (index points)")
    fig.tight_layout()
    fig.savefig(out / "02_prediction_comparison.png", dpi=180)
    plt.close(fig)
    # Distinguish a model chosen by VALIDATION from the lowest observed TEST error.
    # Picking groups after inspecting test results would make the claimed test optimistic.
    company_names = [n for n in summary.index if n.startswith("Group_") or n == "All_50"]
    validated = summary.loc[company_names, "Validation_MAE_mean"].idxmin()
    best_test = summary.loc[company_names, "MAE_mean"].idxmin()
    baseline = float(summary.loc["Persistence", "MAE_mean"])
    # Improvement = 100 x (baseline MAE - All-50 MAE) / baseline MAE.
    # Positive means smaller error than persistence; negative means worse.
    gain = 100 * (baseline - summary.loc["All_50", "MAE_mean"]) / baseline if baseline else float("nan")
    table = summary.round(3).to_string()
    text = (
        "# NIFTY 50 company-data comparison\n\n"
        f"Dates: {audit['first_date']} to {audit['last_date']}. "
        f"Common test targets: {len(actual)}. Test begins {audit['test_start']}.\n\n"
        "## Measured results\n\n" + table + "\n\n"
        f"All-50 MAE improvement versus persistence: {gain:.2f}% "
        "(negative means worse).\n\n"
        f"Company model chosen by validation MAE before test comparison: {validated}.\n"
        f"Lowest observed company-model test MAE: {best_test}; this is a descriptive "
        "comparison, not an independently validated model-selection result.\n\n"
        "## Interpretation and limitations\n\n"
        "- Company CNN inputs contain company OHLC only; index OHLC is used only "
        "by the separate NIFTY-only comparator. Historical NIFTY Close supplies targets.\n"
        "- Each later one-day forecast can use earlier actual test observations. "
        "This is not a multi-month open-loop forecast.\n"
        "- Company selection and ranking use the initial fitting period only. "
        "The five seeded groups are fixed before training, not optimised on test scores.\n"
        "- All models are scored on identical retained dates. Missing-window exclusions "
        "are recorded in window_audit.csv and can bias coverage of difficult days.\n"
        "- Layer settings and training budgets are shared. All-50 has more input "
        "weights than a group of 10; parameter counts are reported, so the effect of "
        "company count cannot be separated perfectly from model capacity.\n"
        "- SD across seeds measures training variability, not a statistical confidence "
        "interval. A single historical holdout cannot establish trading profitability.\n"
        "- Automatic stocks are a liquid 50-stock panel, not a certified historical "
        "NIFTY constituent universe. Raw prices may contain corporate-action jumps; "
        "membership, adjusted prices and symbol mappings require a separate audit.\n"
        "- NIFTY-only is retrained under THIS protocol. Its scores may differ from "
        "the earlier residual CNN; do not mix metrics from different experiments.\n"
        "- More companies do not necessarily produce better forecasts. Longer "
        "history and walk-forward evaluation are needed for stronger conclusions.\n")
    (out / "analysis_report.md").write_text(text, encoding="utf-8")


# ============================================================================
# 14. RUN THE COMPLETE EXPERIMENT IN ORDER
# ============================================================================
# This is the entry point when you run: python comparison.py
# Command-line options change file paths, lookback, seeds and epoch limits.
# The default runs seven CNN configurations with three seeds each: 21 CNN runs.
# Each CNN run includes validation training followed by a fresh refit.
def main():
    # Example commands (type these into your terminal, not inside Python):
    #   python comparison.py --prepare-only
    #   python comparison.py
    #   python comparison.py --stocks dataset_sorted.xlsx --seeds 42 --epochs 20
    #   python comparison.py --help
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stocks", type=Path)
    p.add_argument("--index", type=Path, default=Path("nifty50_matched.csv"))
    p.add_argument("--companies", type=Path, default=Path("companies_50.txt"))
    p.add_argument("--output", type=Path, default=Path("comparison_results"))
    p.add_argument("--lookback", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--group-seed", type=int, default=42)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    # If --stocks was omitted, look for the familiar dataset filenames in this folder.
    if args.stocks is None:
        args.stocks = next((Path(s) for s in ["dataset_sorted.xlsx", "dataset.txt",
                          "dataset(1).txt", "dataset.csv"] if Path(s).exists()), None)
    if args.stocks is None or not args.stocks.exists():
        p.error("Place dataset_sorted.xlsx or dataset.txt here, or pass --stocks PATH.")
    if args.lookback < 5 or args.epochs < 1:
        p.error("lookback must be >=5 and epochs >=1.")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Seeds must be distinct.")
    args.output.mkdir(parents=True, exist_ok=True)
    # Refuse accidental result mixing; choose another output folder for a new experiment.
    if (args.output / "metrics_by_seed.csv").exists():
        p.error("Results already exist. Use --output with a new folder name.")
    # STEP 1: load, validate, align and split the data; save groups and coverage audits.
    index, panel, groups, target, fit_end, train_end, audit = prepare(args, args.output)
    write_json(args.output / "run_config.json", vars(args))
    # Stop here when auditing data only. TensorFlow is not needed for this mode.
    if args.prepare_only:
        print("Prepared data audit and fixed groups; no models trained.")
        return
    # STEP 2: import the deep-learning library only when model training is requested.
    import tensorflow as tf
    # A small experiment does not need a large CPU thread pool.
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass
    write_json(args.output / "versions.json", {"tensorflow": tf.__version__,
               "numpy": np.__version__, "pandas": pd.__version__})
    close = index.CLOSE.to_numpy(dtype=float)
    # STEP 3: collect identical held-out answers and the previous-close baseline.
    # The baseline predicts that the next closing value equals the latest observed Close.
    test_target = target[target >= train_end]
    actual, previous = close[test_target], close[test_target-1]
    rows = [{"Model": "Persistence", "Seed": -1, **metrics(actual, previous, previous),
             "Selected_epochs": 0, "Parameters": 0, "Validation_MAE": np.nan, "Seconds": 0}]
    predictions = {}
    # STEP 4: build the six company-only feature tables: All_50 and five groups of ten.
    inputs = {}
    for name, members in groups.items():
        columns = [(feature, symbol) for feature in OHLC for symbol in members]
        inputs[name] = panel.loc[:, columns].to_numpy(dtype=float)
        write_json(args.output / (name + "_feature_order.json"), columns)
    # Add a seventh CNN as a comparator using only index OHLC, not company features.
    inputs["NIFTY_only"] = index[OHLC].to_numpy(dtype=float)
    # STEP 5: train each configuration with each seed and save its individual predictions.
    for name, values in inputs.items():
        predictions[name] = []
        for seed in args.seeds:
            print(f"Training {name}, seed {seed}, {values.shape[1]} features...", flush=True)
            predicted, details = train_one(tf, values, close, target, fit_end, train_end,
                                          args, seed, args.output / name / str(seed))
            predictions[name].append(predicted)
            rows.append({"Model": name, "Seed": seed,
                         **metrics(actual, predicted, previous), **details})
            save_csv(pd.DataFrame({"Date": index.index[test_target], "Actual": actual,
                                   "Predicted": predicted, "Previous_Close": previous}),
                     args.output / name / str(seed) / "predictions.csv")
    # STEP 6: compare measured errors and create graphs and the written analysis.
    report_and_plots(args.output, rows, predictions, index.index[test_target],
                     actual, previous, audit)
    # STEP 7: bundle the generated report, tables, graphs and models into a results ZIP.
    shutil.make_archive(str(args.output.resolve()), "zip", root_dir=args.output)
    print("Done. Read", (args.output / "analysis_report.md").resolve())
    print("Results ZIP:", str(args.output.resolve()) + ".zip")


# Run main() when this file is executed directly. Importing it for tests does not train models.
if __name__ == "__main__":
    main()

