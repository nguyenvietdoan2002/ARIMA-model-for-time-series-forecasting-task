from __future__ import annotations


# Markers turn into noise once a series has thousands of points, so long
# series such as TDDB are drawn as plain lines.
MARKER_POINT_LIMIT = 500


def pick_line_mode(values) -> str:
    """Return a Plotly line mode that stays readable for long series."""
    try:
        point_count = len(values)
    except TypeError:
        return "lines+markers"

    return "lines" if point_count > MARKER_POINT_LIMIT else "lines+markers"


def get_plotly_go() -> object:
    """Import Plotly graph objects with a user-friendly error."""
    try:
        import plotly.graph_objects as go
    except ModuleNotFoundError as exc:
        raise ValueError(
            "The `plotly` package is missing. Install the dependencies from `requirements.txt` before viewing charts."
        ) from exc

    return go


def create_line_figure(
    x_values,
    y_values,
    name: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
) -> object:
    """Create a line chart with the shared Plotly layout."""
    go = get_plotly_go()
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode=pick_line_mode(y_values),
            name=name,
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        margin=dict(l=20, r=20, t=50, b=20),
        height=380,
    )
    return figure


def create_bar_figure(
    x_values,
    y_values,
    name: str,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
) -> object:
    """Create a bar chart with the shared Plotly layout."""
    go = get_plotly_go()
    figure = go.Figure(data=[go.Bar(x=x_values, y=y_values, name=name)])
    figure.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        margin=dict(l=20, r=20, t=50, b=20),
        height=320,
    )
    return figure


def create_multi_line_figure(
    series_list: list[dict],
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 380,
) -> object:
    """Create a multi-series line chart with the shared Plotly layout."""
    go = get_plotly_go()
    figure = go.Figure()
    for series in series_list:
        figure.add_trace(
            go.Scatter(
                x=series["x"],
                y=series["y"],
                mode=series.get("mode") or pick_line_mode(series["y"]),
                name=series["name"],
            )
        )

    figure.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        margin=dict(l=20, r=20, t=50, b=20),
        height=height,
    )
    return figure
