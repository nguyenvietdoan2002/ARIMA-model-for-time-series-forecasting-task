import streamlit as st

from src.app_state import clear_arima_results, get_arima_results, save_arima_results
from src.data_utils import (
    BUNDLED_DATASET_NAME,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_TEST_SIZE,
    DEFAULT_TRAIN_SIZE,
    load_bundled_dataset,
    load_csv_sample,
    prepare_time_series_dataframe,
    read_csv_columns,
)
from src.diagnostics import create_acf_figure, create_acf_pacf_figures, get_allowed_lag_range
from src.modeling import fit_arima_workflow
from src.plotting import create_multi_line_figure
from src.stationarity import (
    apply_differencing,
    create_time_series_figure,
    run_adf_test,
    suggest_d_order,
)


PLACEHOLDER_PREVIEW = [
    {"time": "...", "value": "..."},
    {"time": "...", "value": "..."},
    {"time": "...", "value": "..."},
]
BUNDLED_SOURCE_LABEL = f"Use bundled dataset ({BUNDLED_DATASET_NAME})"
UPLOAD_SOURCE_LABEL = "Upload your own CSV"
SUGGESTED_D_KEY = "suggested_d_result"
SUGGESTED_D_TRACE_KEY = "suggested_d_trace"
SELECTED_DIFF_ORDER_KEY = "selected_diff_order"


def render_chart(dataframe, time_column: str, value_column: str, title: str) -> None:
    """Render a time-series chart with graceful error handling."""
    try:
        figure = create_time_series_figure(
            dataframe,
            time_column=time_column,
            value_column=value_column,
            title=title,
        )
    except ValueError as error:
        st.error(str(error))
    else:
        st.plotly_chart(figure, width="stretch")


def render_preview(dataframe, caption: str) -> None:
    """Render a compact dataframe preview."""
    st.dataframe(dataframe.head(20), width="stretch")
    st.caption(caption)


def load_selected_dataset(source: str) -> tuple[object | None, str | None]:
    """Load the bundled dataset only."""
    if source == BUNDLED_SOURCE_LABEL:
        return load_bundled_dataset(DEFAULT_SAMPLE_SIZE), BUNDLED_DATASET_NAME
    return None, None


def get_default_column_index(columns: list[str], candidates: list[str]) -> int:
    """Return the first matching column index from candidate names."""
    lowered_columns = [column.lower() for column in columns]
    for candidate in candidates:
        if candidate in lowered_columns:
            return lowered_columns.index(candidate)
    return 0


def select_time_and_value_columns(columns: list[str]) -> tuple[str, str]:
    """Render the time/value column selectors with sensible defaults."""
    default_time_index = get_default_column_index(columns, ["time", "date", "timestamp", "datetime"])
    default_value_index = get_default_column_index(columns, ["ig", "value", "sales", "close", "y"])
    if default_value_index == default_time_index:
        default_value_index = 0 if len(columns) == 1 else (1 if default_time_index == 0 else 0)

    time_column = st.selectbox("Time column", columns, index=default_time_index)
    value_options = [column for column in columns if column != time_column]
    value_column = st.selectbox(
        "Value column",
        value_options,
        index=min(default_value_index, len(value_options) - 1),
    )
    return time_column, value_column


def render_adf_result(title: str, result: dict) -> None:
    """Render a compact ADF summary."""
    st.markdown(f"**{title}**")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("ADF statistic", f"{result['statistic']:.4f}")
    metric_col2.metric("p-value", f"{result['p_value']:.4f}")
    st.caption(result["decision"])


def render_adf_section(original_series_df, differenced_df, value_column: str) -> None:
    """Render ADF tests for the original and selected differenced series."""
    st.subheader("ADF test")
    st.caption(
        "Small p-value: stronger evidence that the series is stationary. "
        "Large p-value: not enough evidence that the series is stationary."
    )

    left_col, right_col = st.columns(2)
    try:
        original_adf = run_adf_test(original_series_df, value_column)
    except ValueError as error:
        left_col.warning(str(error))
    else:
        with left_col:
            render_adf_result("Original series", original_adf)

    try:
        differenced_adf = run_adf_test(differenced_df, value_column)
    except ValueError as error:
        right_col.warning(str(error))
    else:
        with right_col:
            render_adf_result("Currently selected series", differenced_adf)


def render_suggest_d_section(prepared_df, time_column: str, value_column: str) -> None:
    """Render the d suggestion action and trace table."""
    action_col, info_col = st.columns([1, 2])
    with action_col:
        if st.button("Suggest d"):
            try:
                suggested_d, trace_df = suggest_d_order(
                    prepared_df,
                    time_column=time_column,
                    value_column=value_column,
                )
            except ValueError as error:
                st.warning(str(error))
            else:
                st.session_state[SUGGESTED_D_KEY] = suggested_d
                st.session_state[SUGGESTED_D_TRACE_KEY] = trace_df
                st.session_state[SELECTED_DIFF_ORDER_KEY] = suggested_d

    suggested_d = st.session_state.get(SUGGESTED_D_KEY)
    trace_df = st.session_state.get(SUGGESTED_D_TRACE_KEY)

    with info_col:
        if suggested_d is not None:
            st.info(f"Suggested d: `{suggested_d}`. You can still adjust d manually below.")

    if trace_df is not None:
        st.dataframe(trace_df, width="stretch")


def render_acf_pacf_section(dataframe, value_column: str) -> None:
    """Render ACF/PACF controls and charts."""
    st.subheader("4. ACF/PACF")
    st.caption(
        "Read ACF/PACF on a series that has been made stationary. "
        "PACF usually hints at an initial `p`, while ACF usually hints at an initial `q`."
    )

    try:
        min_lag, max_lag = get_allowed_lag_range(len(dataframe))
    except ValueError as error:
        st.warning(str(error))
        return

    lag_count = st.slider(
        "Number of lags",
        min_value=min_lag,
        max_value=max_lag,
        value=min(10, max_lag),
    )

    try:
        acf_figure, pacf_figure = create_acf_pacf_figures(
            dataframe,
            value_column=value_column,
            lags=lag_count,
        )
    except ValueError as error:
        st.warning(str(error))
        return

    acf_col, pacf_col = st.columns(2)
    with acf_col:
        st.plotly_chart(acf_figure, width="stretch")
    with pacf_col:
        st.plotly_chart(pacf_figure, width="stretch")


def render_saved_results() -> None:
    """Render persisted ARIMA results at the end of the page."""
    arima_results = get_arima_results()
    if not arima_results:
        st.info("No forecast yet. Pick the parameters and press `Run ARIMA`.")
        return

    p_value, d_value, q_value = arima_results["order"]
    st.markdown(f"**Current model: `ARIMA({p_value},{d_value},{q_value})`**")
    st.caption(
        f"Trained on {arima_results['train_size']} points and evaluated on "
        f"{arima_results['test_size']} points."
    )

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("MAE", f"{arima_results['mae']:.6g}")
    metric_col2.metric("RMSE", f"{arima_results['rmse']:.6g}")

    st.subheader("Actual vs forecast")
    try:
        forecast_figure = create_multi_line_figure(
            [
                {
                    "x": arima_results["test_forecast_df"][arima_results["time_column"]],
                    "y": arima_results["test_forecast_df"]["actual"],
                    "name": "Actual",
                },
                {
                    "x": arima_results["test_forecast_df"][arima_results["time_column"]],
                    "y": arima_results["test_forecast_df"]["forecast"],
                    "name": "Forecast",
                },
            ],
            title="Actual vs forecast on the test set",
            xaxis_title=arima_results["time_column"],
            yaxis_title=arima_results["value_column"],
        )
    except ValueError as error:
        st.warning(str(error))
    else:
        st.plotly_chart(forecast_figure, width="stretch")

    st.subheader("Forecast on the test set")
    st.dataframe(arima_results["test_forecast_df"], width="stretch")

    st.subheader("Residual diagnostics")
    st.caption("Residuals scattered around 0 with no visible autocorrelation are usually a good sign.")
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    summary_col1.metric("Residual mean", f"{arima_results['residual_summary']['mean']:.6g}")
    summary_col2.metric("Residual std", f"{arima_results['residual_summary']['std']:.6g}")
    summary_col3.metric("Ljung-Box p-value", f"{arima_results['ljung_box_pvalue']:.4f}")
    st.caption(
        "A larger Ljung-Box p-value usually means there is no strong evidence of "
        "significant autocorrelation left in the residuals."
    )

    try:
        residual_figure = create_multi_line_figure(
            [
                {
                    "x": arima_results["residual_df"][arima_results["time_column"]],
                    "y": arima_results["residual_df"]["residual"],
                    "name": "Residual",
                }
            ],
            title="Residuals of the series used to fit the model",
            xaxis_title=arima_results["time_column"],
            yaxis_title="Residual",
        )
    except ValueError as error:
        st.warning(str(error))
    else:
        st.plotly_chart(residual_figure, width="stretch")

    try:
        residual_acf_figure = create_acf_figure(
            arima_results["residual_df"],
            value_column="residual",
            lags=10,
            title="Residual ACF",
        )
    except ValueError as error:
        st.warning(str(error))
    else:
        st.plotly_chart(residual_acf_figure, width="stretch")

    st.dataframe(arima_results["residual_df"].head(20), width="stretch")

    st.subheader("Future forecast")
    st.dataframe(arima_results["future_forecast_df"], width="stretch")


def sync_results_with_current_selection(dataset_name: str, time_column: str, value_column: str) -> None:
    """Clear saved results if the current dataset selection has changed."""
    arima_results = get_arima_results()
    should_clear = False
    if arima_results and (
        arima_results.get("dataset_name") != dataset_name
        or arima_results.get("time_column") != time_column
        or arima_results.get("value_column") != value_column
    ):
        should_clear = True

    if should_clear:
        clear_arima_results()
        st.session_state.pop(SUGGESTED_D_KEY, None)
        st.session_state.pop(SUGGESTED_D_TRACE_KEY, None)
        st.session_state.pop(SELECTED_DIFF_ORDER_KEY, None)


def render_modeling_section(prepared_df, time_column: str, value_column: str, default_d: int) -> None:
    """Render ARIMA controls and persist results to session state."""
    st.subheader("5. Pick p, d, q and fit ARIMA")
    st.caption("Keep the UI simple: pick the parameters, split train/test, then read the forecast below.")
    st.markdown(
        """
        - `p`: number of lags in the AR part
        - `d`: differencing order
        - `q`: number of lags in the MA part
        """
    )

    model_col, config_col = st.columns([1, 1])
    with model_col:
        p_value = st.number_input("p", min_value=0, max_value=5, value=1, step=1)
        d_value = st.number_input("d", min_value=0, max_value=2, value=default_d, step=1)
        q_value = st.number_input("q", min_value=0, max_value=5, value=1, step=1)

    with config_col:
        max_test_size = max(1, len(prepared_df) - 2)
        test_size = st.slider(
            "Number of test points",
            min_value=1,
            max_value=max_test_size,
            value=min(DEFAULT_TEST_SIZE, max_test_size),
        )
        future_steps = st.number_input(
            "Number of future forecast steps",
            min_value=1,
            max_value=200,
            value=10,
            step=1,
        )

    train_size = len(prepared_df) - test_size
    st.markdown(f"**Model about to be fitted: `ARIMA({p_value},{d_value},{q_value})`**")
    st.caption(f"Split: {train_size} training points and {test_size} test points.")

    if not st.button("Run ARIMA", type="primary"):
        return

    with st.spinner("Fitting ARIMA..."):
        try:
            arima_results = fit_arima_workflow(
                prepared_df,
                time_column=time_column,
                value_column=value_column,
                order=(p_value, d_value, q_value),
                test_size=test_size,
                future_steps=future_steps,
            )
        except ValueError as error:
            clear_arima_results()
            st.error(str(error))
            return

    save_arima_results(
        dataset_name=st.session_state.get("selected_dataset_name", ""),
        time_column=time_column,
        value_column=value_column,
        order=arima_results["order"],
        train_size=arima_results["train_size"],
        test_size=arima_results["test_size"],
        mae=arima_results["mae"],
        rmse=arima_results["rmse"],
        test_forecast_df=arima_results["test_forecast_df"],
        future_forecast_df=arima_results["future_forecast_df"],
        residual_df=arima_results["residual_df"],
        residual_summary=arima_results["residual_summary"],
        ljung_box_pvalue=arima_results["ljung_box_pvalue"],
    )

    p_value, d_value, q_value = arima_results["order"]
    st.success(
        f"Successfully fitted `ARIMA({p_value},{d_value},{q_value})`. The results are shown below."
    )


def main() -> None:
    """Render the single-page ARIMA demo flow."""
    st.title("ARIMA Lab")
    st.caption("A single visual page that goes from the input data to the forecast and its metrics.")

    st.subheader("1. Pick the data")
    st.caption(
        f"Use the bundled `{BUNDLED_DATASET_NAME}` dataset for a quick demo, or upload your own CSV. "
        f"The bundled dataset is limited to the first {DEFAULT_SAMPLE_SIZE} points "
        f"({DEFAULT_TRAIN_SIZE} for training and {DEFAULT_TEST_SIZE} for testing)."
    )

    source = st.radio(
        "Data source",
        options=[BUNDLED_SOURCE_LABEL, UPLOAD_SOURCE_LABEL],
        horizontal=True,
    )
    uploaded_file = None
    if source == UPLOAD_SOURCE_LABEL:
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    try:
        raw_df, dataset_name = load_selected_dataset(source)
    except ValueError as error:
        clear_arima_results()
        st.error(str(error))
        return

    if raw_df is None:
        if uploaded_file is None:
            clear_arima_results()
            st.dataframe(PLACEHOLDER_PREVIEW, width="stretch")
            st.caption("No data yet. Upload a CSV file to continue.")
            return

        try:
            columns = read_csv_columns(uploaded_file)
        except ValueError as error:
            clear_arima_results()
            st.error(str(error))
            return

        dataset_name = uploaded_file.name
        st.session_state["selected_dataset_name"] = dataset_name
        st.success(f"Using data: `{dataset_name}`")

        select_col, info_col = st.columns([1, 1])
        with select_col:
            time_column, value_column = select_time_and_value_columns(columns)
            sample_size = st.number_input(
                "Number of points to load",
                min_value=100,
                max_value=100000,
                value=DEFAULT_SAMPLE_SIZE,
                step=100,
            )

        with info_col:
            st.write(
                """
                For heavy CSV files the app will:
                - read the header first so you can pick the columns
                - then load only the two selected columns
                - and load only the number of points you asked for
                """
            )

        try:
            raw_df = load_csv_sample(
                uploaded_file,
                time_column=time_column,
                value_column=value_column,
                sample_size=int(sample_size),
            )
        except ValueError as error:
            clear_arima_results()
            st.error(str(error))
            return
    else:
        st.session_state["selected_dataset_name"] = dataset_name
        st.success(f"Using data: `{dataset_name}` (first {len(raw_df)} points)")

        columns = raw_df.columns.tolist()
        select_col, info_col = st.columns([1, 1])
        with select_col:
            time_column, value_column = select_time_and_value_columns(columns)

        with info_col:
            st.write(
                """
                The data will be:
                - converted to a numeric or `datetime` time axis
                - sorted in increasing time order
                - reduced to the two selected columns for the ARIMA demo
                """
            )

    sync_results_with_current_selection(dataset_name, time_column, value_column)

    try:
        prepared_df = prepare_time_series_dataframe(
            raw_df,
            time_column=time_column,
            value_column=value_column,
        )
        original_series_df = apply_differencing(
            prepared_df,
            time_column=time_column,
            value_column=value_column,
            order=0,
        )
    except ValueError as error:
        clear_arima_results()
        st.error(str(error))
        return

    st.divider()
    st.subheader("2. Look at the original series")
    st.caption("Get a quick feel for the trend and the volatility before trying differencing.")
    render_chart(original_series_df, time_column, value_column, "Original time series")
    render_preview(
        original_series_df,
        "Preview of the original data after normalising the time column and sorting by time.",
    )

    st.divider()
    st.subheader("3. Differencing")
    st.caption("d = 0: no differencing. d = 1: first-order differencing. d = 2: second-order differencing.")
    render_suggest_d_section(prepared_df, time_column, value_column)

    if SELECTED_DIFF_ORDER_KEY not in st.session_state:
        st.session_state[SELECTED_DIFF_ORDER_KEY] = 0

    diff_order = st.radio(
        "Differencing order to inspect",
        options=[0, 1, 2],
        format_func=lambda value: {
            0: "d = 0: no differencing",
            1: "d = 1: first-order differencing",
            2: "d = 2: second-order differencing",
        }[value],
        horizontal=True,
        key=SELECTED_DIFF_ORDER_KEY,
    )

    try:
        differenced_df = apply_differencing(
            prepared_df,
            time_column=time_column,
            value_column=value_column,
            order=diff_order,
        )
    except ValueError as error:
        clear_arima_results()
        st.error(str(error))
        return

    diff_title = {
        0: "Series currently displayed",
        1: "Series after first-order differencing",
        2: "Series after second-order differencing",
    }[diff_order]
    render_chart(differenced_df, time_column, value_column, diff_title)
    render_preview(differenced_df, "Preview of the differenced data used for the ACF/PACF section.")
    render_adf_section(original_series_df, differenced_df, value_column)

    st.divider()
    render_acf_pacf_section(differenced_df, value_column)

    st.divider()
    render_modeling_section(prepared_df, time_column, value_column, diff_order)

    st.divider()
    st.subheader("6. Forecast and metrics")
    st.caption("The results are gathered at the bottom of the page for an easier visual demo.")
    render_saved_results()


main()
