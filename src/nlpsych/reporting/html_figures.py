"""Interactive Plotly figures in HTML reports, with the Plotly library embedded only once.

Each figure becomes a plain <div> plus a small script; the Plotly library is added once to
the page head, so the report stays viewable offline without carrying a copy of the library
per figure (which made reports with several figures tens of megabytes).

Figure text is user-controlled. Plotly serializes figure JSON with '<' and '/' escaped
(\\u003c, \\u002f), so text cannot close the script element, and Plotly.js renders labels
with its own restricted markup rather than as HTML.
"""

from __future__ import annotations

PLOTLY_MARKER = "<!-- nlpsych:plotly-library -->"


def figure_div(figure, div_id: str, height: str = "560px") -> str:
    import plotly.io as pio

    return pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=False,
        validate=True,
        div_id=div_id,
        default_height=height,
    )


def with_plotly_library(html: str) -> str:
    """Insert the Plotly library once into the page head (only if a figure needs it)."""
    if "Plotly.newPlot" not in html or PLOTLY_MARKER in html:
        return html
    from plotly.offline import get_plotlyjs

    script = f"{PLOTLY_MARKER}<script type='text/javascript'>{get_plotlyjs()}</script>"
    return html.replace("</head>", script + "</head>", 1)
