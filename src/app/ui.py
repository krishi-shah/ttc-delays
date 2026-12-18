"""Shared look for the dashboard: page headers, chart styling and a little CSS.

Colours and fonts match ``.streamlit/config.toml``; series colours come from ``data.py``.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

INK, MUTED, GRID, SURFACE = "#191919", "#5b6573", "#e7e7e7", "#ffffff"
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"

pio.templates["ttc"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=13, color=INK),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=["#257de0", "#f47230", "#00b894", "#f2a600"],
        xaxis=dict(
            gridcolor=GRID, linecolor="#c9ced6", zeroline=False, showgrid=False, automargin=True
        ),
        yaxis=dict(
            gridcolor=GRID, linecolor=GRID, zeroline=False, rangemode="tozero", automargin=True
        ),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor="#c9ced6", font=dict(family=FONT, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        margin=dict(l=64, r=16, t=40, b=48),
    )
)

_CSS = """
<style>
.block-container {max-width: 1220px; padding-top: 2.2rem; padding-bottom: 3rem;}
.ttc-eyebrow {color: #1f6fd1; font-size: .78rem; font-weight: 600; letter-spacing: .08em;
  text-transform: uppercase; margin-bottom: .15rem;}
.ttc-intro {color: #5b6573; font-size: 1.02rem; line-height: 1.55; max-width: 60rem;
  margin: -.4rem 0 1.4rem 0;}
.ttc-card-title {font-weight: 650; font-size: 1.02rem; margin-bottom: .25rem;}
.ttc-muted {color: #5b6573; font-size: .88rem;}
[data-testid="stSidebar"] a {text-decoration: none;}
[data-testid="stMetric"] {background: #ffffff;}
h2 {margin-top: 1.6rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, intro: str | None = None, eyebrow: str | None = None) -> None:
    """Eyebrow label, title and a muted one-paragraph introduction."""
    inject_css()
    if eyebrow:
        st.markdown(f'<div class="ttc-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    if intro:
        st.markdown(f'<p class="ttc-intro">{intro}</p>', unsafe_allow_html=True)


def chart(fig: go.Figure, height: int = 380, **layout) -> None:
    """Render a Plotly figure with the dashboard template."""
    fig.update_layout(template="ttc", height=height, **layout)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
