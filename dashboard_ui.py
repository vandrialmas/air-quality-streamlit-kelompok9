"""Shared visual language, Light/Dark theme engine, and interactive Plotly builders for the dashboard."""
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

COLORS = ["#14b897", "#5b8def", "#f59e0b", "#b47aea", "#7a8fa6"]
MODEL_COLORS = {
    "hybrid": "#14b897",
    "pso": "#5b8def",
    "ga": "#f59e0b",
    "baseline": "#b47aea",
    "persistensi": "#7a8fa6",
}


def is_dark():
    return st.session_state.get("theme_mode", "light") == "dark"


def toggle_theme():
    st.session_state["theme_mode"] = "light" if is_dark() else "dark"


def theme_palette():
    if is_dark():
        return {
            "bg": "#0b121b",
            "surface": "#131e2c",
            "surface_alt": "#1a293c",
            "sidebar": "#0f1824",
            "border": "#283c54",
            "text": "#e6eff8",
            "muted": "#9cb0c6",
            "heading": "#f5f9fd",
            "accent": "#22d3ae",
            "accent_bg": "rgba(34, 211, 174, 0.16)",
            "actual": "#f0f6fc",
            "grid": "#203144",
            "axis": "#2c4159",
            "hero_grad": "linear-gradient(120deg, #0f2938 0%, #163e4b 55%, #1b3248 100%)",
            "hero_border": "#2b5b6c",
            "plotly_template": "plotly_dark",
            "bar_muted": "#344b63",
        }
    return {
        "bg": "#f4f7fb",
        "surface": "#ffffff",
        "surface_alt": "#eef4f9",
        "sidebar": "#ffffff",
        "border": "#dce5ef",
        "text": "#1b3140",
        "muted": "#5a6e82",
        "heading": "#102837",
        "accent": "#118f76",
        "accent_bg": "#dff5ef",
        "actual": "#1f3347",
        "grid": "#ebf0f5",
        "axis": "#d8e2ec",
        "hero_grad": "linear-gradient(120deg, #122b39 0%, #1e4956 58%, #235964 100%)",
        "hero_border": "#366875",
        "plotly_template": "plotly_white",
        "bar_muted": "#b4c6d4",
    }


def styles():
    p = theme_palette()
    dark = is_dark()
    shadow = "0 6px 20px rgba(0, 0, 0, 0.30)" if dark else "0 4px 14px rgba(18, 43, 57, 0.05)"
    primary_fg = "#04221b" if dark else "#ffffff"
    dark_only_css = """
    /* Dark-mode overrides for canvas tables, alerts, popovers, tooltips, and metric deltas */
    [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        filter: invert(0.905) hue-rotate(180deg);
        border: 1px solid #c8beb0 !important;
    }
    [data-testid="stAlertContainer"],
    [data-testid="stAlert"],
    div[role="alert"] {
        background-color: #162b3d !important;
        border: 1px solid #2b4f6e !important;
        color: #eaf4ff !important;
    }
    [data-testid="stAlertContainer"] p,
    [data-testid="stAlertContainer"] span,
    [data-testid="stAlertContainer"] b,
    [data-testid="stAlertContainer"] strong,
    [data-testid="stAlertContainer"] li,
    [data-testid="stAlertContainer"] code,
    div[role="alert"] p,
    div[role="alert"] span {
        color: #eaf4ff !important;
    }
    [data-testid="stAlertContainer"] code {
        background-color: rgba(255, 255, 255, 0.12) !important;
    }
    [data-testid="stMetricDelta"] {
        background: rgba(34, 211, 174, 0.18) !important;
        border-radius: 999px !important;
        padding: 2px 9px !important;
        width: fit-content !important;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] div,
    [data-testid="stMetricDelta"] span,
    [data-testid="stMetricDelta"] svg {
        color: #5eead4 !important;
        fill: #5eead4 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] div,
    div[data-baseweb="tooltip"],
    div[data-baseweb="tooltip"] div,
    div[role="tooltip"],
    div[role="tooltip"] div,
    [data-testid="stTooltipContent"],
    [data-testid="stTooltipErrorContent"],
    ul[data-testid="stSelectboxVirtualDropdown"],
    div[role="listbox"],
    li[role="option"],
    div[data-baseweb="calendar"],
    div[data-baseweb="calendar"] div {
        background-color: #18283b !important;
        color: #f1f7fe !important;
        border-color: #314d6b !important;
    }
    div[data-baseweb="popover"]:has([data-testid="stTooltipContent"]),
    div[data-baseweb="popover"] > div:has([data-testid="stTooltipContent"]),
    [data-testid="stTooltipContent"] {
        background-color: #18283b !important;
        border: 1px solid #355577 !important;
        border-radius: 10px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45) !important;
    }
    [data-testid="stTooltipContent"] *,
    [data-testid="stTooltipErrorContent"] *,
    div[data-baseweb="tooltip"] *,
    div[role="tooltip"] *,
    li[role="option"] * {
        color: #f1f7fe !important;
    }
    [data-testid="stTooltipIcon"] svg,
    [data-testid="stTooltipHoverTarget"] svg {
        color: #9cb0c6 !important;
        fill: #9cb0c6 !important;
    }
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #243b55 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #162436 !important;
        border-color: #2b415a !important;
        color: #e6eff8 !important;
    }
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] p {
        color: #cbd8e6 !important;
    }
    """ if dark else ""

    st.markdown(f"""<style>
    :root {{
        --bg: {p['bg']};
        --surface: {p['surface']};
        --surface-alt: {p['surface_alt']};
        --sidebar: {p['sidebar']};
        --border: {p['border']};
        --text: {p['text']};
        --muted: {p['muted']};
        --heading: {p['heading']};
        --accent: {p['accent']};
        --accent-bg: {p['accent_bg']};
    }}
    .stApp {{
        background: var(--bg) !important;
        color: var(--text) !important;
        transition: background 0.2s ease, color 0.2s ease;
    }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}
    .block-container {{
        max-width: 1460px;
        padding-top: 1.25rem;
        padding-bottom: 2.2rem;
    }}
    [data-testid="stSidebar"] {{
        background: var(--sidebar) !important;
        border-right: 1px solid var(--border) !important;
    }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {{
        color: var(--text) !important;
    }}
    h1, h2, h3, h4 {{
        color: var(--heading) !important;
        letter-spacing: -0.03em;
    }}
    h1 {{ font-weight: 760 !important; }}
    h3 {{ font-size: 1.12rem !important; }}
    .stApp p, .stApp li, .stApp label {{
        color: var(--text);
    }}
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
        color: var(--muted) !important;
    }}
    [data-testid="stMetric"] {{
        background: var(--surface) !important;
        padding: 16px 18px;
        border: 1px solid var(--border) !important;
        border-radius: 14px;
        min-height: 114px;
        box-shadow: {shadow};
        transition: transform 0.16s ease, border-color 0.16s ease;
    }}
    [data-testid="stMetric"]:hover {{
        transform: translateY(-2px);
        border-color: var(--accent) !important;
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{
        color: var(--muted) !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.3 !important;
        font-size: 0.83rem !important;
    }}
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {{
        color: var(--heading) !important;
        font-weight: 720 !important;
        font-size: clamp(1.2rem, 1.58vw, 1.58rem) !important;
        letter-spacing: -0.025em;
        line-height: 1.25 !important;
    }}
    [data-testid="stMetric"] button svg {{
        fill: var(--muted) !important;
        color: var(--muted) !important;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"] > div {{
        background: var(--surface) !important;
        border-color: var(--border) !important;
        border-radius: 14px !important;
        box-shadow: {shadow};
    }}
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpanderDetails"] {{
        background-color: var(--surface) !important;
        border-color: var(--border) !important;
        color: var(--heading) !important;
        border-radius: 12px !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background-color: var(--surface-alt) !important;
    }}
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary svg {{
        color: var(--heading) !important;
        fill: var(--heading) !important;
        font-weight: 600 !important;
    }}
    [data-testid="stTabs"] button[role="tab"] p {{
        color: var(--muted) !important;
        font-weight: 600;
    }}
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {{
        color: var(--accent) !important;
    }}
    span[data-baseweb="tag"] {{
        background-color: var(--accent-bg) !important;
        border: 1px solid var(--accent) !important;
    }}
    span[data-baseweb="tag"] span,
    span[data-baseweb="tag"] svg {{
        color: var(--accent) !important;
        fill: var(--accent) !important;
        font-weight: 600 !important;
    }}
    .stButton button,
    .stDownloadButton button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stLinkButton"] a {{
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease !important;
        background-color: var(--surface-alt) !important;
        color: var(--heading) !important;
        border: 1px solid var(--border) !important;
    }}
    .stButton button p,
    .stButton button span,
    .stDownloadButton button p,
    .stDownloadButton button span,
    [data-testid="stBaseButton-secondary"] p,
    [data-testid="stBaseButton-secondary"] span,
    [data-testid="stLinkButton"] a p,
    [data-testid="stLinkButton"] a span {{
        color: var(--heading) !important;
    }}
    .stButton button:hover,
    .stDownloadButton button:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stLinkButton"] a:hover {{
        border-color: var(--accent) !important;
        color: var(--accent) !important;
    }}
    .stButton button[kind="primary"],
    [data-testid="stBaseButton-primary"] {{
        background-color: var(--accent) !important;
        border-color: var(--accent) !important;
        color: {primary_fg} !important;
    }}
    .stButton button[kind="primary"] p,
    .stButton button[kind="primary"] span,
    [data-testid="stBaseButton-primary"] p,
    [data-testid="stBaseButton-primary"] span {{
        color: {primary_fg} !important;
        font-weight: 700 !important;
    }}
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stDataEditor"] {{
        border-radius: 12px;
        overflow: hidden;
    }}
    .topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 10px 16px;
        margin-bottom: 12px;
        box-shadow: {shadow};
    }}
    .topbar-title {{
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
        font-size: 0.85rem;
        color: var(--muted);
    }}
    .topbar-title b {{
        color: var(--heading);
    }}
    .topbar-pill {{
        display: inline-block;
        background: var(--accent-bg);
        color: var(--accent);
        font-weight: 700;
        font-size: 0.75rem;
        padding: 4px 10px;
        border-radius: 999px;
        letter-spacing: 0.03em;
    }}
    .hero {{
        background: {p['hero_grad']};
        border: 1px solid {p['hero_border']};
        border-radius: 20px;
        padding: 28px 32px;
        color: #ffffff;
        margin: 6px 0 22px;
        box-shadow: {shadow};
    }}
    .hero .eyebrow {{
        color: #9ce5d1;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.12em;
    }}
    .hero h1 {{
        color: #ffffff !important;
        font-size: clamp(1.72rem, 2.8vw, 2.45rem);
        margin: 8px 0 8px;
        padding: 0;
    }}
    .hero p {{
        color: #d6e7ec !important;
        max-width: 820px;
        line-height: 1.62;
        margin-bottom: 14px;
    }}
    .hero .tag {{
        display: inline-block;
        border: 1px solid rgba(156, 229, 209, 0.38);
        background: rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 4px 12px;
        color: #e8f7f4 !important;
        font-size: 0.75rem;
        margin-right: 6px;
        margin-top: 4px;
    }}
    .brand {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 6px 0 14px;
    }}
    .brand b {{
        font-size: 1.08rem;
        color: var(--heading) !important;
    }}
    .brand small {{
        color: var(--muted) !important;
    }}
    .brand-mark {{
        background: var(--accent-bg);
        color: var(--accent) !important;
        border-radius: 13px;
        padding: 11px 10px;
        font-weight: 800;
        font-size: 0.92rem;
    }}
    .flow {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 12px;
        margin: 12px 0;
    }}
    .flow > div {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 16px 18px;
        color: var(--heading);
        font-weight: 650;
        box-shadow: {shadow};
        transition: transform 0.15s ease, border-color 0.15s ease;
    }}
    .flow > div:hover {{
        transform: translateY(-2px);
        border-color: var(--accent);
    }}
    .flow small {{
        display: block;
        font-weight: 400;
        color: var(--muted);
        margin-top: 6px;
        line-height: 1.45;
    }}
    .info-card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-left: 4px solid var(--accent);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: {shadow};
    }}
    .info-card b {{
        color: var(--heading);
        display: block;
        margin-bottom: 4px;
    }}
    .info-card small {{
        color: var(--muted);
        line-height: 1.5;
        display: block;
    }}
    .param-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 10px;
        margin: 8px 0 14px;
    }}
    .param-box {{
        background: var(--surface-alt);
        border: 1px solid var(--border);
        border-radius: 11px;
        padding: 12px 14px;
    }}
    .param-box .k {{
        font-size: 0.74rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .param-box .v {{
        font-size: 1.03rem;
        font-weight: 700;
        color: var(--heading);
        margin-top: 3px;
    }}
    .footnote {{
        color: var(--muted);
        font-size: 0.77rem;
        border-top: 1px solid var(--border);
        margin-top: 28px;
        padding-top: 14px;
    }}
    @media(max-width: 640px) {{
        .block-container {{ padding-top: 0.8rem; }}
        .hero {{ padding: 22px 18px; }}
        [data-testid="stMetric"] {{ min-height: 98px; padding: 14px; }}
    }}
    {dark_only_css}
    </style>""", unsafe_allow_html=True)


def top_bar(page_name, source_name):
    dark = is_dark()
    mode_badge = "Mode Gelap Aktif" if dark else "Mode Terang Aktif"
    toggle_label = "☀️ Mode Terang" if dark else "🌙 Mode Gelap"
    left, right = st.columns([4.1, 1.2], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="topbar"><div class="topbar-title">'
            f'<span class="topbar-pill">CO(GT) + NOx(GT)</span>'
            f'<span><b>{escape(page_name)}</b> · {escape(source_name)} · 6-HP PSO + Residual RNN + Fuzzy 2-Input</span>'
            f'</div><span style="font-size:0.76rem;color:var(--muted);">{mode_badge}</span></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.button(
            toggle_label,
            on_click=toggle_theme,
            key="top_theme_toggle",
            width="stretch",
            help="Ubah tampilan antara Mode Terang dan Mode Gelap.",
        )


def hero(title, description, tags):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">AIR QUALITY LAB / KELOMPOK 09 · TEKNIK ELEKTRO ITK</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p>'
        + "".join(f'<span class="tag">{escape(t)}</span>' for t in tags)
        + "</div>",
        unsafe_allow_html=True,
    )


def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def figure(ylabel="", height=340):
    p = theme_palette()
    fig = go.Figure()
    fig.update_layout(
        template=p["plotly_template"],
        height=height,
        margin=dict(l=18, r=26, t=76, b=30),
        font=dict(family="sans-serif", color=p["text"], size=12),
        paper_bgcolor=p["surface"],
        plot_bgcolor=p["surface"],
        colorway=COLORS,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.03,
            yanchor="bottom",
            x=0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["text"], size=11),
        ),
        yaxis_title=ylabel,
    )
    fig.update_xaxes(showgrid=False, linecolor=p["axis"], tickfont=dict(color=p["muted"]), title_font=dict(color=p["muted"]))
    fig.update_yaxes(gridcolor=p["grid"], zeroline=False, tickfont=dict(color=p["muted"]), title_font=dict(color=p["muted"]))
    return fig


def show(fig, key=None):
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        key=key,
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )


def prediction_chart(data, models, labels, ylabel="CO (mg/m³)", height=365):
    p = theme_palette()
    fig = figure(ylabel, height)
    if data.empty:
        return fig
    # Preserve gaps so a line does not imply a missing observation exists.
    data = data.set_index("timestamp_target").sort_index().asfreq("h")
    if "aktual" in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data.index,
                y=data.aktual,
                name="Aktual",
                mode="lines",
                line=dict(color=p["actual"], width=2.2),
                connectgaps=False,
            )
        )
    for key in models:
        if key in data.columns:
            dash = "dot" if key == "persistensi" else "solid"
            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=data[key],
                    name=labels.get(key, "Persistensi"),
                    mode="lines",
                    line=dict(color=MODEL_COLORS.get(key, COLORS[0]), width=2, dash=dash),
                    connectgaps=False,
                )
            )
    fig.update_xaxes(title="Waktu target", tickformat="%d %b\n%H:%M")
    return fig


def history_chart(logs, xlabel, ylabel):
    fig = figure(ylabel)
    for record in logs:
        h = record["history"]
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(h) + 1)),
                y=h,
                mode="lines+markers",
                name=f"Seed {record['seed']}",
            )
        )
    fig.update_xaxes(title=xlabel, dtick=1)
    return fig


def number(value, decimals=3):
    return "—" if value is None or pd.isna(value) else f"{value:.{decimals}f}"
