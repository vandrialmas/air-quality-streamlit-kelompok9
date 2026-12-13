"""Shared visual language for the Streamlit dashboard."""
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

COLORS = ["#159b82", "#647bd4", "#db9441", "#aa6cb8", "#536a82"]
MODEL_COLORS = dict(zip(["hybrid", "baseline", "ga", "pso", "persistensi"], COLORS))


def styles():
    st.markdown("""<style>
    .stApp { background: #f6f8fb; }
    .block-container { max-width: 1440px; padding-top: 2.1rem; padding-bottom: 2rem; }
    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e4eaf0; }
    h1,h2,h3 { letter-spacing: -.035em; }
    h1 { font-weight: 750 !important; }
    h3 { font-size: 1.16rem !important; }
    [data-testid="stMetric"] { background: white; padding: 20px 22px; border: 1px solid #e1e8ef;
        border-radius: 14px; min-height: 122px; }
    [data-testid="stMetricLabel"] { color: #627183; }
    [data-testid="stMetricValue"] { font-weight: 700; letter-spacing: -.035em; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        border-radius: 12px; overflow: hidden; }
    div[data-testid="stVerticalBlockBorderWrapper"]>div { border-color: #e1e8ef !important; }
    .hero { background: linear-gradient(115deg,#142c3a,#214854); border-radius: 20px;
        padding: 30px 34px; color: #fff; margin: 8px 0 25px; }
    .hero .eyebrow { color: #9ce5d1; font-size: .75rem; font-weight: 700; letter-spacing: .12em; }
    .hero h1 { color: white; font-size: clamp(1.8rem,3.1vw,2.65rem); margin: 10px 0 8px; padding: 0; }
    .hero p { color: #d1e1e7; max-width: 760px; line-height: 1.65; margin-bottom: 14px; }
    .hero .tag { display: inline-block; border: 1px solid #53727a; border-radius: 20px;
        padding: 4px 12px; color: #e3f3f2; font-size: .75rem; margin-right: 6px; margin-top: 4px; }
    .brand { display:flex; align-items:center; gap:12px; padding: 8px 0 16px; }
    .brand b { font-size: 1.12rem; color: #183b47; }
    .brand small { color: #718192; }
    .brand-mark { background:#e0f5ec; color:#127e68; border-radius:13px; padding:12px 10px; font-weight:800; }
    .flow { display:flex; gap:10px; flex-wrap:wrap; margin:12px 0; }
    .flow>div { flex:1; min-width:140px; background:white; border:1px solid #e1e8ef;
        border-radius:12px; padding:18px; color:#1c414c; font-weight:650; }
    .flow small { display:block; font-weight:400; color:#728192; margin-top:5px; }
    .footnote { color: #718192; font-size: .76rem; border-top: 1px solid #e1e8ef; margin-top:30px; padding-top:15px; }
    @media(max-width:640px) { .block-container {padding-top:1rem;} .hero {padding:24px 20px;}
        [data-testid="stMetric"] {min-height:100px; padding:14px;} }
    </style>""", unsafe_allow_html=True)


def hero(title, description, tags):
    st.markdown(f'<div class="hero"><div class="eyebrow">AIR QUALITY LAB / KELOMPOK 09</div>'
                f'<h1>{escape(title)}</h1><p>{escape(description)}</p>'
                + "".join(f'<span class="tag">{escape(t)}</span>' for t in tags) + '</div>',
                unsafe_allow_html=True)


def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)


def figure(ylabel="", height=340):
    fig = go.Figure()
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=16, r=16, t=25, b=25),
                      font=dict(family="sans-serif", color="#526476", size=12),
                      paper_bgcolor="white", plot_bgcolor="white", colorway=COLORS,
                      hovermode="x unified", legend=dict(orientation="h", y=1.13, x=0), yaxis_title=ylabel)
    fig.update_xaxes(showgrid=False, linecolor="#e6edf3")
    fig.update_yaxes(gridcolor="#edf1f5", zeroline=False)
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def prediction_chart(data, models, labels, ylabel="CO (mg/m³)"):
    fig = figure(ylabel, 365)
    if data.empty:
        return fig
    # Preserve gaps so a line does not imply a missing observation exists.
    data = data.set_index("timestamp_target").sort_index().asfreq("h")
    fig.add_trace(go.Scatter(x=data.index, y=data.aktual, name="Aktual", mode="lines",
                             line=dict(color="#293d50", width=2), connectgaps=False))
    for key in models:
        fig.add_trace(go.Scatter(x=data.index, y=data[key], name=labels.get(key, "Persistensi"),
                                 mode="lines", line=dict(color=MODEL_COLORS[key], width=2), connectgaps=False))
    fig.update_xaxes(title="Waktu target", tickformat="%d %b\n%H:%M")
    return fig


def history_chart(logs, xlabel, ylabel):
    fig = figure(ylabel)
    for record in logs:
        h = record["history"]
        fig.add_trace(go.Scatter(x=list(range(1, len(h) + 1)), y=h, mode="lines+markers",
                                 name=f"Seed {record['seed']}"))
    fig.update_xaxes(title=xlabel, dtick=1)
    return fig


def number(value, decimals=3):
    return "—" if value is None or pd.isna(value) else f"{value:.{decimals}f}"
