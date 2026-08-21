import streamlit as st


st.set_page_config(
    page_title="ARIMA Demo Lab",
    layout="wide",
    initial_sidebar_state="expanded",
)


lab_page = st.Page(
    "page/3_ARIMA_Lab.py",
    title="ARIMA Lab",
    default=True,
)

navigation = st.navigation({"Demo": [lab_page]})

with st.sidebar:
    st.title("ARIMA Demo Lab")
    st.caption("A visual demo flow for trying ARIMA on time-series data.")
    st.divider()
    st.markdown(
        """
        Steps:

        1. Use the bundled `TDDB.csv` dataset or upload a CSV file
        2. Look at the original series
        3. Try differencing and check stationarity
        4. Inspect ACF/PACF
        5. Pick `p, d, q` and fit ARIMA
        6. Read the forecast, residuals and metrics on the same page
        """
    )

navigation.run()
