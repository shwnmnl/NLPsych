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


def borrow_parent_plotly(html: str) -> str:
    """Replace the embedded Plotly library with one borrowed from the embedding page.

    For the read-only web demo only: its report preview is an iframe inside an app that already
    loads Plotly and exposes it as ``window.NLPSYCH_PLOTLY``. Saves about 4.5 MB per report.
    Exported reports keep the embedded library so they work offline.
    """
    start = html.find(PLOTLY_MARKER)
    if start < 0:
        return html
    end = html.index("</script>", start) + len("</script>")
    # The parent's Plotly resolves element ids in the parent document, so ids are looked up
    # here, in the report's own document, before each call.
    borrowed = (
        "<script>(function () {"
        "var P = window.parent && window.parent.NLPSYCH_PLOTLY; if (!P) return;"
        "var el = function (gd) { return typeof gd === 'string' ? document.getElementById(gd) : gd; };"
        "var shim = Object.create(P);"
        "['newPlot', 'react', 'relayout', 'restyle', 'purge'].forEach(function (name) {"
        "shim[name] = function (gd) { var args = [].slice.call(arguments, 1);"
        "return P[name].apply(P, [el(gd)].concat(args)); }; });"
        "window.Plotly = shim; })();</script>"
    )
    return html[:start] + PLOTLY_MARKER + borrowed + html[end:]
