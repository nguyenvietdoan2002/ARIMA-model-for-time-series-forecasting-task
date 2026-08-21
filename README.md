# ARIMA Demo Lab

This Streamlit app focuses on a single visual demo experience: pick the data,
look at the series, try differencing, inspect ACF/PACF, fit ARIMA and read the
forecast, all on the same page.

## How to run

### Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
streamlit run app.py
```

### PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Demo flow

The app follows exactly this flow:

1. Pick the data:
   - use the bundled dataset in `data/TDDB.csv`
   - or upload your own CSV
2. Look at the original series
3. Try first-order or second-order differencing
4. Inspect ACF/PACF to get an initial hint for `p` and `q`
5. Suggest `d` from the stationarity checks, while still allowing manual overrides
6. Pick `p, d, q` and fit ARIMA
7. Read `Actual vs Forecast`, residual diagnostics, the future forecast, `MAE`
   and `RMSE` at the bottom of the page

## Bundled dataset

`data/TDDB.csv` is a time-dependent dielectric breakdown measurement with two
columns:

- `Time`: elapsed time in seconds, stored as a plain number
- `IG`: the measured gate current

The app loads only the **first 4000 points** of this dataset. With the default
test size the split is **3000 training points and 1000 test points**. The split
sizes live in `src/data_utils.py` as `DEFAULT_SAMPLE_SIZE`, `DEFAULT_TRAIN_SIZE`
and `DEFAULT_TEST_SIZE`, and the number of test points can still be changed from
the UI slider.

## Input data requirements

A CSV should have at least:

- a time column that can be converted to a number or to `datetime`
- a value column that can be converted to a number

The app will automatically:

- convert the time column to a numeric or `datetime` axis
- sort the rows in increasing time order
- clean up invalid data at every step that needs it

## Project structure

```text
.
├── app.py
├── page/
│   └── 3_ARIMA_Lab.py
├── src/
│   ├── app_state.py
│   ├── data_utils.py
│   ├── diagnostics.py
│   ├── modeling.py
│   ├── plotting.py
│   └── stationarity.py
├── data/
│   ├── TDDB.csv
│   └── sample_series.csv
├── requirements.txt
└── PLAN.md
```

## Notes

- The app does not use `auto_arima`.
- Forecast results are kept in `st.session_state` so they stay visible after the
  model button is pressed.
- The core ARIMA logic lives in `src/modeling.py`.
- The future forecast is produced after refitting the model on the full dataset.
- Charts drop their point markers above 500 points so long series stay readable.
