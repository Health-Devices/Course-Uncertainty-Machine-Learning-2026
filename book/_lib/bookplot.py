"""Helpers for the interactive figures in the course book.

Readers do not need this file to follow the material. It does two things:

* ``show(fig)`` puts a Plotly figure on the page. Plotly itself is loaded once
  per page by the site (see ``html_js_files`` in ``_config.yml``).
* ``slider_figure(values, build, ...)`` makes a figure with a slider. Every
  slider position is computed in advance when the book is built, so the page
  works without a running Python kernel.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from IPython.display import HTML, display
from plotly.subplots import make_subplots

# Colours used consistently across the Kalman filter chapters.
C = {
    "truth": "#111827",
    "meas": "#dc2626",
    "pred": "#2563eb",
    "post": "#16a34a",
    "band": "rgba(22,163,74,0.18)",
    "pred_band": "rgba(37,99,235,0.15)",
    "gain": "#7c3aed",
    "grey": "#6b7280",
    "orange": "#ea580c",
}

FONT = dict(family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size=13)


def show(fig: go.Figure, height: int | None = None) -> None:
    """Render a Plotly figure as HTML in the built page."""
    fig.update_layout(
        template="plotly_white",
        font=FONT,
        margin=dict(l=60, r=20, t=115, b=50),
        title=dict(yref="container", y=0.98, yanchor="top", x=0.01, xanchor="left", pad=dict(t=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        hoverlabel=dict(font=FONT),
    )
    if height:
        fig.update_layout(height=height)
    html = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
        },
    )
    display(HTML(html))


def slider_figure(values, build, label: str, fmt: str = "{:g}", active: int = 0,
                  rows: int = 1, cols: int = 1, subplot_titles=None, **subplot_kw) -> go.Figure:
    """Figure whose content changes with a slider.

    ``build(v)`` returns ``(items, title)`` where ``items`` is a list of Plotly
    traces, or of ``(trace, row, col)`` tuples when the figure has subplots.
    """
    if rows * cols > 1:
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=subplot_titles, **subplot_kw)
    else:
        fig = go.Figure()
    groups, titles = [], []
    for v in values:
        items, title = build(v)
        start = len(fig.data)
        for it in items:
            if isinstance(it, tuple):
                trace, r, c = it
                fig.add_trace(trace, row=r, col=c)
            else:
                fig.add_trace(it)
        groups.append(set(range(start, len(fig.data))))
        titles.append(title)
    n = len(fig.data)
    steps = []
    for i, v in enumerate(values):
        visible = [j in groups[i] for j in range(n)]
        steps.append(dict(method="update", label=fmt.format(v),
                          args=[{"visible": visible}, {"title.text": titles[i]}]))
    for j in range(n):
        fig.data[j].visible = j in groups[active]
    fig.update_layout(
        title=dict(text=titles[active]),
        sliders=[dict(active=active, steps=steps, pad=dict(t=45, b=10),
                      currentvalue=dict(prefix=f"{label} = ", font=dict(size=14)))],
    )
    return fig


def band(x, mean, sd, k: float = 2.0, color: str = C["band"], name: str = "±2σ band",
         showlegend: bool = True, legendgroup: str | None = None):
    """Shaded region mean ± k·sd as a single closed trace."""
    x = np.asarray(x)
    upper = np.asarray(mean) + k * np.asarray(sd)
    lower = np.asarray(mean) - k * np.asarray(sd)
    return go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([upper, lower[::-1]]),
                      fill="toself", fillcolor=color, line=dict(width=0), hoverinfo="skip",
                      name=name, showlegend=showlegend, legendgroup=legendgroup)


def ellipse(mean, cov, k: float = 2.0, n: int = 100):
    """Points on the k-sigma ellipse of N(mean, cov) in 2-D."""
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    vals = np.clip(vals, 0, None)
    t = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(t), np.sin(t)])
    pts = (vecs @ np.diag(k * np.sqrt(vals)) @ circle).T + np.asarray(mean)
    return pts[:, 0], pts[:, 1]


def gauss_pdf(x, m, var):
    return np.exp(-0.5 * (x - m) ** 2 / var) / np.sqrt(2 * np.pi * var)
