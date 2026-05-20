"""
MLOps-style batch job: OHLCV signal pipeline.
Computes a rolling-mean-based binary signal on close prices.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure root logger to write to both file and stdout."""
    logger = logging.getLogger("mlops")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Stdout handler
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str) -> dict:
    """Parse and validate config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open() as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    if not isinstance(cfg["seed"], int):
        raise ValueError(f"'seed' must be an integer, got {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"]:
        raise ValueError("'version' must be a non-empty string")

    return cfg


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(input_path: str) -> pd.DataFrame:
    """Load and validate the OHLCV CSV."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Columns present: {list(df.columns)}"
        )

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null values.")

    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(close: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling mean with min_periods=window.
    The first (window-1) rows will be NaN and are excluded from signal computation.
    """
    return close.rolling(window=window, min_periods=window).mean()


def compute_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    signal = 1 if close > rolling_mean else 0.
    Rows where rolling_mean is NaN are excluded (signal stays NaN there).
    """
    valid = rolling_mean.notna()
    signal = pd.Series(np.nan, index=close.index)
    signal[valid] = (close[valid] > rolling_mean[valid]).astype(int)
    return signal


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict) -> None:
    Path(output_path).write_text(json.dumps(payload, indent=2))


def write_error_metrics(output_path: str, version: str, message: str) -> None:
    payload = {
        "version": version,
        "status": "error",
        "error_message": message,
    }
    try:
        write_metrics(output_path, payload)
    except Exception:
        pass  # best-effort; don't mask the original error


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MLOps OHLCV signal pipeline")
    parser.add_argument("--input",   required=True, help="Path to input CSV")
    parser.add_argument("--config",  required=True, help="Path to config YAML")
    parser.add_argument("--output",  required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log file")
    return parser.parse_args()


def main():
    args = parse_args()

    logger = setup_logging(args.log_file)
    start_time = time.time()
    version = "unknown"

    logger.info("=== Job started ===")
    logger.info(
        "Args: input=%s  config=%s  output=%s  log=%s",
        args.input, args.config, args.output, args.log_file,
    )

    try:
        # --- Config ---
        logger.info("Loading config from: %s", args.config)
        cfg = load_config(args.config)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]
        logger.info(
            "Config loaded — version=%s  seed=%d  window=%d",
            version, seed, window,
        )

        # Set seed for reproducibility
        np.random.seed(seed)
        logger.debug("numpy random seed set to %d", seed)

        # --- Dataset ---
        logger.info("Loading dataset from: %s", args.input)
        df = load_dataset(args.input)
        logger.info("Dataset loaded — %d rows, columns: %s", len(df), list(df.columns))

        # --- Rolling mean ---
        logger.info("Computing rolling mean (window=%d) on 'close'", window)
        df["rolling_mean"] = compute_rolling_mean(df["close"], window)
        nan_rows = df["rolling_mean"].isna().sum()
        logger.debug(
            "Rolling mean computed; %d leading NaN rows excluded from signal", nan_rows
        )

        # --- Signal ---
        logger.info("Generating binary signal (close > rolling_mean → 1, else 0)")
        df["signal"] = compute_signal(df["close"], df["rolling_mean"])
        valid_signals = df["signal"].dropna()
        rows_processed = int(len(valid_signals))
        signal_rate = float(valid_signals.mean())
        logger.info(
            "Signal generated — rows_processed=%d  signal_rate=%.4f",
            rows_processed, signal_rate,
        )

        # --- Metrics ---
        latency_ms = int((time.time() - start_time) * 1000)
        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics)
        logger.info("Metrics written to: %s", args.output)
        logger.info("Metrics summary: %s", json.dumps(metrics))
        logger.info("=== Job completed successfully ===")

        # Print final metrics to stdout (required for Docker)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        error_msg = str(exc)
        logger.error("Job failed: %s", error_msg, exc_info=True)
        write_error_metrics(args.output, version, error_msg)
        logger.info("=== Job ended with error ===")
        print(
            json.dumps({"version": version, "status": "error", "error_message": error_msg},
                       indent=2)
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
