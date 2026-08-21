from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd


BUNDLED_DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "TDDB.csv"
BUNDLED_DATASET_NAME = "TDDB.csv"

# Demo protocol: keep the first 4000 rows, fit on 3000 and evaluate on 1000.
DEFAULT_SAMPLE_SIZE = 4000
DEFAULT_TEST_SIZE = 1000
DEFAULT_TRAIN_SIZE = DEFAULT_SAMPLE_SIZE - DEFAULT_TEST_SIZE


def _validate_selected_columns(dataframe: pd.DataFrame, time_column: str, value_column: str) -> None:
    """Validate the selected time and value columns."""
    if time_column not in dataframe.columns:
        raise ValueError("The time column was not found in the data.")

    if value_column not in dataframe.columns:
        raise ValueError("The value column was not found in the data.")

    if time_column == value_column:
        raise ValueError("The time column and the value column must be different.")


def load_csv_data(file_obj: BinaryIO) -> pd.DataFrame:
    """Load a full CSV file when the file size is reasonable."""
    try:
        file_obj.seek(0)
        dataframe = pd.read_csv(file_obj)
    except Exception as exc:  # pragma: no cover - defensive error mapping
        raise ValueError("Could not read the CSV file. Please check the file format.") from exc

    if dataframe.empty:
        raise ValueError("The CSV file contains no data.")

    return dataframe


def read_csv_columns(file_obj: BinaryIO) -> list[str]:
    """Read only CSV headers so large files do not load fully upfront."""
    try:
        file_obj.seek(0)
        columns = pd.read_csv(file_obj, nrows=0).columns.tolist()
    except Exception as exc:  # pragma: no cover - defensive error mapping
        raise ValueError("Could not read the header of the CSV file.") from exc

    if not columns:
        raise ValueError("The CSV file contains no columns.")

    return columns


def load_csv_sample(
    file_obj: BinaryIO,
    time_column: str,
    value_column: str,
    sample_size: int,
) -> pd.DataFrame:
    """Load only selected columns and the first N rows from a CSV file."""
    if sample_size < 1:
        raise ValueError("The sample size must be greater than 0.")

    try:
        file_obj.seek(0)
        dataframe = pd.read_csv(
            file_obj,
            usecols=[time_column, value_column],
            nrows=sample_size,
        )
    except ValueError as exc:
        raise ValueError("Could not read the selected columns from the CSV file.") from exc
    except Exception as exc:  # pragma: no cover - defensive error mapping
        raise ValueError("Could not read the sample from the CSV file.") from exc

    if dataframe.empty:
        raise ValueError("The selected sample contains no data.")

    return dataframe


def load_bundled_dataset(sample_size: int = DEFAULT_SAMPLE_SIZE) -> pd.DataFrame:
    """Load the first N rows of the bundled TDDB dataset for demo purposes."""
    if sample_size < 1:
        raise ValueError("The sample size must be greater than 0.")

    try:
        dataframe = pd.read_csv(BUNDLED_DATASET_PATH, nrows=sample_size)
    except Exception as exc:  # pragma: no cover - file access depends on environment
        raise ValueError(
            f"Could not read `{BUNDLED_DATASET_NAME}` in the `data/` directory."
        ) from exc

    if dataframe.empty:
        raise ValueError("The bundled dataset contains no data.")

    return dataframe


def coerce_time_column(time_series: pd.Series) -> pd.Series:
    """Convert a time column to numeric when possible, otherwise to datetime.

    TDDB stores elapsed time as seconds, so a numeric time axis has to be
    supported alongside the calendar dates used by classic demo datasets.
    """
    stripped = time_series.astype("string").str.strip()

    numeric_time = pd.to_numeric(stripped, errors="coerce")
    if numeric_time.notna().any():
        return numeric_time.astype("float64")

    return pd.to_datetime(stripped, errors="coerce", format="mixed")


def prepare_time_series_dataframe(
    dataframe: pd.DataFrame,
    time_column: str,
    value_column: str,
) -> pd.DataFrame:
    """Normalize the selected time column and sort the data by time."""
    _validate_selected_columns(dataframe, time_column, value_column)

    prepared_df = dataframe[[time_column, value_column]].copy()
    prepared_df[time_column] = coerce_time_column(prepared_df[time_column])

    if prepared_df[time_column].isna().all():
        raise ValueError("The time column could not be converted to a number or to `datetime`.")

    prepared_df = prepared_df.dropna(subset=[time_column]).sort_values(by=time_column)
    prepared_df = prepared_df.reset_index(drop=True)

    return prepared_df
