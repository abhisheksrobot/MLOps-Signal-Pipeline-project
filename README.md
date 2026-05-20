# MLOps Signal Pipeline — Task 0

A minimal MLOps-style batch job that computes a rolling-mean binary signal on OHLCV close prices, producing structured metrics and detailed logs. Built for reproducibility, observability, and Docker-first deployment.

---

## Repository layout

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Pipeline configuration
├── data.csv         # 10 000-row OHLCV dataset
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output (successful run)
├── run.log          # Sample log (successful run)
└── README.md
```

---

## Local run

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input   data.csv \
  --config  config.yaml \
  --output  metrics.json \
  --log-file run.log
```

Final metrics JSON is printed to stdout and written to `metrics.json`.  
Detailed logs are written to `run.log`.

---

## Docker build & run

```bash
# Build
docker build -t mlops-task .

# Run (exits 0 on success, non-zero on failure)
docker run --rm mlops-task
```

The container bundles `data.csv` and `config.yaml`, runs the pipeline, and prints the metrics JSON to stdout.

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | `numpy.random.seed` value (42)       |
| `window`  | int    | Rolling mean window size (5)         |
| `version` | string | Pipeline version tag ("v1")          |

---

## Signal logic

1. **Rolling mean** — computed on `close` with `window` periods (`min_periods=window`).  
   The first `window-1` rows produce NaN and are **excluded** from signal computation.
2. **Signal** — `1` if `close > rolling_mean`, else `0`.
3. **`rows_processed`** — count of rows where a valid signal was produced.
4. **`signal_rate`** — mean of all valid signal values.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 18,
  "seed": 42,
  "status": "success"
}
```

Error output (e.g. missing column):

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high']"
}
```

---

## Validation & error handling

The pipeline validates:

- Config file exists and contains `seed`, `window`, `version` with correct types
- Input CSV exists, is parseable, is non-empty, and contains `close`
- All errors write an error `metrics.json` and exit with code 1

---

## Reproducibility

`numpy.random.seed(seed)` is set immediately after config load, ensuring deterministic output for any fixed `seed` + `window` combination.
