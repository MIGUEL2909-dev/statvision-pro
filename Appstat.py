# -*- coding: utf-8 -*-
"""
StatVision Pro - version 2
Application d'analyse statistique (style tableau de bord R Shiny).

Modules : données & nettoyage, exploration, liaisons, inférence,
ACP, AFC, classification (CAH / k-means / supervisée), régression,
sondages (tirage + estimation), séries temporelles, rapport PDF.

Lancer :  streamlit run Appstat.py
"""
import functools
import hashlib
import hmac
import io
import os
import re
import sqlite3
import time
from contextlib import closing
from html import unescape as _unescape
from contextlib import contextmanager
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from fpdf import FPDF

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURATION DE LA PAGE
# =============================================================================
st.set_page_config(page_title="StatVision Pro", page_icon=":material/monitoring:",
                   layout="wide")

# Palette (style shinydashboard) : fond clair, texte foncé -> contraste garanti
BLUE, GREEN, ORANGE, RED, PURPLE, TEAL = ("#2563eb", "#15803d", "#d9480f",
                                          "#e11d48", "#7c3aed", "#0d9488")
PALETTE = [BLUE, GREEN, PURPLE, ORANGE, TEAL, RED, "#db2777", "#64748b"]
TEXT = "#1f2d3d"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');
__FA_IMPORT__

:root { color-scheme: light; }
.stApp, .stMarkdown, p, label, li, td, th, h1, h2, h3, h4, h5, h6, button, input, textarea {
    font-family: 'Source Sans 3', 'Segoe UI', sans-serif;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main { background: #f2f6fd !important; }
header[data-testid="stHeader"] { background: #ffffff !important; border-bottom: 3px solid #2563eb; }
header[data-testid="stHeader"] * { color: #333333 !important; }
footer { visibility: hidden; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 4.8rem !important; max-width: 1450px; }
[data-testid="stCaptionContainer"] { opacity: 1 !important; }

/* ---------- Texte de la zone principale ---------- */
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] h4, [data-testid="stMain"] h5 { color: #1f2d3d !important; font-weight: 600; }
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] *, [data-testid="stMain"] [data-testid="stCaptionContainer"] *,
[data-testid="stMain"] [data-testid="stSliderThumbValue"], [data-testid="stMain"] [data-testid="stTickBarMin"],
[data-testid="stMain"] [data-testid="stTickBarMax"] { color: #1f2d3d !important; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] * { color: #5f6b76 !important; }
[data-testid="stMain"] a { color: #1d4ed8 !important; }

/* ---------- Champs de saisie ---------- */
[data-testid="stMain"] [data-baseweb="input"], [data-testid="stMain"] [data-baseweb="base-input"],
[data-testid="stMain"] [data-baseweb="textarea"], [data-testid="stMain"] [data-baseweb="select"] > div {
    background: #ffffff !important; border-color: #bcc8e0 !important; border-radius: 3px !important; }
[data-testid="stMain"] input, [data-testid="stMain"] textarea,
[data-testid="stMain"] [data-baseweb="select"] div, [data-testid="stMain"] [data-baseweb="select"] span,
[data-testid="stMain"] [data-baseweb="select"] input {
    color: #1f2d3d !important; -webkit-text-fill-color: #1f2d3d !important; }
[data-testid="stMain"] [data-baseweb="select"] svg { fill: #1f2d3d !important; }
[data-testid="stMain"] [data-baseweb="tag"] { background: #2563eb !important; }
[data-testid="stMain"] [data-baseweb="tag"] * { color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="popover"] ul {
    background: #ffffff !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li *, [role="option"], [role="option"] * {
    color: #1f2d3d !important; -webkit-text-fill-color: #1f2d3d !important; }
[data-baseweb="popover"] li:hover, [role="option"][aria-selected="true"] { background: #e0e9fd !important; }
[data-testid="stMain"] [data-baseweb="radio"] > div:first-child, [data-testid="stMain"] [data-baseweb="checkbox"] > span:first-child {
    border-color: #2563eb !important; }

/* ---------- Onglets ---------- */
[data-baseweb="tab-list"] { background: #ffffff !important; border-bottom: 1px solid #d9e1f2; border-radius: 3px 3px 0 0; }
button[data-baseweb="tab"] p { color: #5f6b76 !important; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #1d4ed8 !important; }
[data-baseweb="tab-highlight"] { background: #2563eb !important; }
[data-baseweb="tab-border"] { background: #d9e1f2 !important; }

/* ---------- Boutons ---------- */
.stButton > button, .stFormSubmitButton > button {
    background: #2563eb !important; border: 1px solid #1d4ed8 !important; border-radius: 3px !important;
    font-weight: 600 !important; box-shadow: none !important; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background: #1d4ed8 !important; border-color: #1e40af !important; }
.stButton > button *, .stFormSubmitButton > button *, .stDownloadButton > button * { color: #ffffff !important; }
.stDownloadButton > button { background: #15803d !important; border: 1px solid #166534 !important; border-radius: 3px !important; font-weight: 600 !important; }
.stDownloadButton > button:hover { background: #166534 !important; }
.stButton > button:disabled { opacity: .5; }
[data-testid="stFileUploaderDropzone"] { background: #f6f8fe !important; border: 1px dashed #97a6c9 !important; }
[data-testid="stFileUploaderDropzone"] * { color: #1f2d3d !important; }
[data-testid="stFileUploaderDropzone"] button { background: #ffffff !important; border: 1px solid #bcc8e0 !important; }

/* ---------- Boîtes (container border) ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { background: #ffffff; }
[data-testid="stExpander"] { background: #ffffff !important; border: 1px solid #d9e1f2 !important; border-radius: 3px; }
[data-testid="stExpander"] summary *, [data-testid="stExpander"] details * { color: #1f2d3d !important; }
[data-testid="stAlert"] { background: #ffffff !important; border: 1px solid #c9d3e8; border-left: 4px solid #2563eb; }
[data-testid="stAlert"] * { color: #1f2d3d !important; }
[data-testid="stMetric"] { background: #ffffff; border-left: 4px solid #2563eb; padding: 12px 16px;
    border-radius: 3px; box-shadow: 0 1px 2px rgba(0,0,0,.12); }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #1d4ed8 !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #5f6b76 !important; font-weight: 600 !important; }
[data-testid="stTable"] td, [data-testid="stTable"] th { color: #1f2d3d !important; }

/* ---------- Barre latérale (menu sombre type shinydashboard) ---------- */
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background: #27235c !important; }
section[data-testid="stSidebar"] * { color: #d4d6f5; }
section[data-testid="stSidebar"] hr { border-color: #3d3a7a !important; }
[data-testid="stSidebarNavLink"] { border-radius: 0 !important; border-left: 3px solid transparent; padding: .42rem .8rem !important; }
[data-testid="stSidebarNavLink"]:hover { background: #1e1a4a !important; }
[data-testid="stSidebarNavLink"]:hover * { color: #ffffff !important; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: #1e1a4a !important; border-left-color: #2563eb; }
[data-testid="stSidebarNavLink"][aria-current="page"] * { color: #ffffff !important; font-weight: 600; }
[data-testid="stNavSectionHeader"], [data-testid="stNavSectionHeader"] * { color: #a9acec !important; text-transform: uppercase;
    font-size: .72rem !important; letter-spacing: .07em; font-weight: 700 !important; }
section[data-testid="stSidebar"] .stButton > button { background: transparent !important; border: 1px solid #5b58a8 !important; }
section[data-testid="stSidebar"] .stButton > button:hover { background: #1e1a4a !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * { color: #d4d6f5 !important; }

/* ---------- Composants personnalisés ---------- */
.page-title { display: flex; align-items: center; gap: 14px; margin: 0 0 16px 0; }
.page-title .ico { width: 46px; height: 46px; border-radius: 3px; background: #2563eb; display: flex;
    align-items: center; justify-content: center; font-size: 21px; flex-shrink: 0; }
.page-title .ico i { color: #ffffff !important; }
.page-title h1 { margin: 0 !important; padding: 0 !important; font-size: 1.75rem !important; line-height: 1.15; }
.page-title small { color: #5f6b76; font-size: .95rem; }
.sec-title { background: #ffffff; border-top: 3px solid #2563eb; border-bottom: 1px solid #e5eaf5; padding: 9px 14px;
    margin: 18px 0 10px 0; font-size: 1.08rem; font-weight: 700; color: #1f2d3d; border-radius: 3px 3px 0 0; }
.sec-title i { color: #2563eb !important; margin-right: 8px; }
.vgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 6px 0 16px 0; }
.vbox { border-radius: 3px; padding: 14px 16px; position: relative; overflow: hidden; box-shadow: 0 1px 2px rgba(0,0,0,.2); }
.vbox, .vbox * { color: #ffffff !important; }
.vbox .v { font-size: 1.9rem; font-weight: 700; line-height: 1.1; }
.vbox .l { font-size: .92rem; margin-top: 2px; }
.vbox .i { position: absolute; right: 12px; top: 10px; font-size: 2.3rem; opacity: .28; }
.c-blue { background: #1d4ed8; } .c-green { background: #15803d; } .c-orange { background: #c2410c; }
.c-red { background: #be123c; } .c-purple { background: #7c3aed; } .c-teal { background: #0f766e; }
.interp { background: #ffffff; border-left: 4px solid #2563eb; padding: 14px 18px; border-radius: 3px;
    margin: 12px 0 18px 0; box-shadow: 0 1px 2px rgba(0,0,0,.12); }
.interp, .interp * { color: #1f2d3d; }
.interp .t { font-weight: 700; color: #1d4ed8 !important; font-size: 1.05rem; margin-bottom: 6px; }
.interp p { margin: 4px 0; }
.cond { display: flex; gap: 10px; align-items: flex-start; padding: 7px 12px; border-radius: 3px; margin: 4px 0; font-size: .96rem; }
.cond, .cond * { color: #1f2d3d; }
.cond i { margin-top: 3px; }
.cond.ok { background: #e3f5ea; border-left: 4px solid #15803d; } .cond.ok i { color: #15803d !important; }
.cond.warn { background: #fdeedd; border-left: 4px solid #c2410c; } .cond.warn i { color: #c2410c !important; }
.cond.fail { background: #fde4ea; border-left: 4px solid #be123c; } .cond.fail i { color: #be123c !important; }
.cond.info { background: #e3ecfd; border-left: 4px solid #1d4ed8; } .cond.info i { color: #1d4ed8 !important; }
.cond-head { font-weight: 700; color: #1f2d3d; margin: 12px 0 4px 0; }
.cond-head i { color: #2563eb !important; margin-right: 6px; }
.mcard { background: #ffffff; border-top: 3px solid #2563eb; border-radius: 3px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,.12); }
.mcard, .mcard * { color: #1f2d3d; }
.mcard .h { font-weight: 700; margin-bottom: 4px; } .mcard .h i { color: #2563eb !important; margin-right: 8px; }
.mcard .d { font-size: .92rem; color: #5f6b76 !important; }
.brand { display: flex; align-items: center; gap: 10px; padding: 6px 4px 12px 4px; }
.brand .logo { width: 38px; height: 38px; border-radius: 3px; background: #2563eb; display: flex; align-items: center; justify-content: center; }
.brand .logo i { color: #ffffff !important; font-size: 18px; }
.brand .n { font-size: 1.2rem; font-weight: 700; color: #ffffff !important; line-height: 1.1; }
.brand .s { font-size: .72rem; color: #a9acec !important; }
.userbox { font-size: .85rem; padding: 4px 4px 8px 4px; }
.userbox i { color: #2563eb !important; margin-right: 6px; }
.hero { background: #ffffff; border-top: 3px solid #2563eb; border-radius: 3px; padding: 26px 28px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(0,0,0,.12); }
.hero, .hero * { color: #1f2d3d; }
.hero h1 { font-size: 2.1rem !important; margin: 0 0 4px 0 !important; }
.hero h1 b { color: #1d4ed8 !important; }
.hero .sub { font-size: 1.05rem; color: #5f6b76 !important; }
.mgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin-top: 6px; }

/* ---------- Habillage coloré (bleu, vert, violet, corail) ---------- */
header[data-testid="stHeader"] { border-bottom: 3px solid transparent; border-image: linear-gradient(90deg, #2563eb, #7c3aed, #15803d, #ea580c) 1; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background: linear-gradient(180deg, #27235c 0%, #34206e 55%, #1f2a5e 100%) !important; }
.page-title .ico, .brand .logo { background: linear-gradient(135deg, #2563eb, #7c3aed); }
.sec-title, .hero { border-top: 3px solid transparent; border-image: linear-gradient(90deg, #2563eb, #7c3aed, #15803d) 1; }
.c-blue { background: linear-gradient(135deg, #2563eb, #4f46e5); }
.c-green { background: linear-gradient(135deg, #15803d, #166534); }
.c-purple { background: linear-gradient(135deg, #7c3aed, #6d28d9); }
.c-orange { background: linear-gradient(135deg, #c2410c, #b45309); }
.c-red { background: linear-gradient(135deg, #be123c, #9f1239); }
.c-teal { background: linear-gradient(135deg, #0f766e, #115e59); }
.mgrid .mcard:nth-child(6n+1) { border-top-color: #2563eb; } .mgrid .mcard:nth-child(6n+1) .h i { color: #2563eb !important; }
.mgrid .mcard:nth-child(6n+2) { border-top-color: #15803d; } .mgrid .mcard:nth-child(6n+2) .h i { color: #15803d !important; }
.mgrid .mcard:nth-child(6n+3) { border-top-color: #7c3aed; } .mgrid .mcard:nth-child(6n+3) .h i { color: #7c3aed !important; }
.mgrid .mcard:nth-child(6n+4) { border-top-color: #ea580c; } .mgrid .mcard:nth-child(6n+4) .h i { color: #ea580c !important; }
.mgrid .mcard:nth-child(6n+5) { border-top-color: #0d9488; } .mgrid .mcard:nth-child(6n+5) .h i { color: #0d9488 !important; }
.mgrid .mcard:nth-child(6n+6) { border-top-color: #db2777; } .mgrid .mcard:nth-child(6n+6) .h i { color: #db2777 !important; }
.stButton > button, .stFormSubmitButton > button { background: linear-gradient(135deg, #2563eb, #4f46e5) !important; border: 0 !important; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background: linear-gradient(135deg, #1d4ed8, #4338ca) !important; }
.stDownloadButton > button { background: linear-gradient(135deg, #15803d, #0f766e) !important; border: 0 !important; }
section[data-testid="stSidebar"] .stButton > button { background: transparent !important; border: 1px solid #7c78d0 !important; }
</style>
"""
_APP_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
_FA_LOCAL = os.path.exists(os.path.join(_APP_DIR, "static", "fa", "css", "all.min.css"))
_FA_IMPORT = ("@import url('/app/static/fa/css/all.min.css');" if _FA_LOCAL else
              "@import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css');")
st.markdown(CSS.replace("__FA_IMPORT__", _FA_IMPORT), unsafe_allow_html=True)


# =============================================================================
# COMPOSANTS D'INTERFACE
# =============================================================================
def html(s):
    """Affiche du HTML (les retraits sont supprimés pour éviter le rendu 'code' de Markdown)."""
    st.markdown(re.sub(r"\n\s*", "\n", s).strip(), unsafe_allow_html=True)


def _plain(x):
    """Texte brut (sans balises HTML) pour le rapport Word."""
    return re.sub(r"\s+", " ", _unescape(re.sub(r"<[^>]+>", " ", str(x)))).strip()


def _capture(item):
    """Mémorise une sortie affichée pour pouvoir l'ajouter au rapport Word."""
    st.session_state.setdefault("_buf", []).append(item)


def page_title(title, sub, icon):
    html(f'<div class="page-title"><div class="ico"><i class="fa-solid {icon}"></i></div>'
         f'<div><h1>{title}</h1><small>{sub}</small></div></div>')
    st.session_state["_page"] = title
    st.session_state["_last_title"] = title
    st.session_state["_slot"] = st.container()      # emplacement du bouton « Ajouter au rapport »


def section(title, icon="fa-chart-simple"):
    html(f'<div class="sec-title"><i class="fa-solid {icon}"></i>{title}</div>')
    st.session_state["_last_title"] = _plain(title)


def vboxes(items):
    """items : liste de (valeur, libellé, icône FontAwesome, couleur)."""
    cells = "".join(
        f'<div class="vbox c-{c}"><div class="v">{v}</div><div class="l">{l}</div>'
        f'<div class="i"><i class="fa-solid {i}"></i></div></div>' for v, l, i, c in items)
    html(f'<div class="vgrid">{cells}</div>')
    _capture({"kind": "table", "title": f"Indicateurs clés : {st.session_state.get('_last_title', '')}",
              "df": pd.DataFrame({"Indicateur": [_plain(l) for _, l, _, _ in items], "Valeur": [re.sub(r"(?<=\d)\.(?=\d)", ",", _plain(v)) for v, _, _, _ in items]})})


def interp(title, *paragraphs):
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    html(f'<div class="interp"><div class="t"><i class="fa-solid fa-lightbulb"></i> {title}</div>{body}</div>')
    _capture({"kind": "text", "title": _plain(title), "paras": [_plain(p) for p in paragraphs]})


_ICONS = {"ok": "fa-circle-check", "warn": "fa-triangle-exclamation",
          "fail": "fa-circle-xmark", "info": "fa-circle-info"}


def callout(kind, text):
    html(f'<div class="cond {kind}"><i class="fa-solid {_ICONS[kind]}"></i><div>{text}</div></div>')


def conditions(items, title="Conditions de validité"):
    """items : liste de (statut, texte), statut dans ok / warn / fail / info.
    Retourne True si aucune condition bloquante (fail)."""
    rows = "".join(f'<div class="cond {s}"><i class="fa-solid {_ICONS[s]}"></i><div>{t}</div></div>'
                   for s, t in items)
    html(f'<div class="cond-head"><i class="fa-solid fa-clipboard-check"></i>{title}</div>{rows}')
    _capture({"kind": "cond", "title": _plain(title), "rows": [(s_, _plain(t_)) for s_, t_ in items]})
    return not any(s == "fail" for s, _ in items)


_PLACEHOLDER = re.compile(r"^#00000([0-9a-fA-F])$")


def _recolor(fig):
    """Streamlit remplace des couleurs d'emplacement (#000001, #000002…) à l'affichage ; on les fixe avec notre palette
    pour que l'écran et l'export Word aient les mêmes couleurs."""
    def one(c):
        m = _PLACEHOLDER.match(c) if isinstance(c, str) else None
        return PALETTE[(int(m.group(1), 16) - 1) % len(PALETTE)] if m else c
    for t in fig.data:
        for part in ("marker", "line"):
            o = getattr(t, part, None)
            if o is None:
                continue
            c = getattr(o, "color", None)
            if isinstance(c, str):
                o.color = one(c)
            cs = getattr(o, "colors", None)
            if cs is not None and not isinstance(cs, str):
                o.colors = [one(x) for x in cs]
    return fig


def show_fig(fig, key=None):
    fig.update_layout(template="plotly_white", paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(color=TEXT, family="Source Sans 3, Segoe UI, sans-serif"),
                      colorway=PALETTE, margin=dict(l=45, r=25, t=55, b=45),
                      legend=dict(font=dict(color=TEXT)))
    fig.update_xaxes(color=TEXT, gridcolor="#e8edf7", zerolinecolor="#c9d3e8")
    fig.update_yaxes(color=TEXT, gridcolor="#e8edf7", zerolinecolor="#c9d3e8")
    _recolor(fig)
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key)
    ttl = _plain(fig.layout.title.text) if fig.layout.title and fig.layout.title.text else st.session_state.get("_last_title", "Graphique")
    _capture({"kind": "fig", "title": ttl, "fig": fig})


def show_df(data, capture=True, **kw):
    try:
        st.dataframe(data, width="stretch", **kw)
    except Exception:
        st.dataframe(data, use_container_width=True, **kw)
    if capture and isinstance(data, (pd.DataFrame, pd.Series)) and len(data) <= 500:
        _capture({"kind": "table", "title": st.session_state.get("_last_title", "Tableau"),
                  "df": data.to_frame() if isinstance(data, pd.Series) else data.copy()})


def btn(label, icon=None, kind="button", **kw):
    """Bouton avec icône Material (repli sans icône sur les anciennes versions)."""
    fn = {"button": st.button, "download": st.download_button,
          "submit": st.form_submit_button}[kind]
    if icon:
        try:
            return fn(label, icon=icon, **kw)
        except TypeError:
            pass
    return fn(label, **kw)


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n.d."
    return f"{x:,.{d}f}".replace(",", " ")


def pfmt(p):
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}".replace(".", ",")


def sig_txt(p, alpha=0.05):
    return "significatif" if p < alpha else "non significatif"


# =============================================================================
# DONNÉES DE DÉMONSTRATION
# =============================================================================
def demo_clients():
    rng = np.random.default_rng(42)
    n = 300
    revenu = rng.normal(25, 5, n).round(2)
    age = rng.integers(18, 65, n)
    achats = np.clip(rng.poisson(5, n), 1, 12).astype(float)
    temps = rng.normal(60, 15, n).round(1)
    depenses = (2.0 * revenu + 3.5 * achats + 0.2 * temps + rng.normal(0, 6, n)).round(2)
    region = rng.choice(["Centre", "Littoral", "Ouest", "Nord"], n)
    p_sat = {"Centre": [.15, .40, .45], "Littoral": [.25, .50, .25],
             "Ouest": [.20, .45, .35], "Nord": [.55, .35, .10]}
    satisf = np.array([rng.choice(["Faible", "Moyen", "Eleve"], p=p_sat[r]) for r in region])
    categ = np.where(revenu + rng.normal(0, 4, n) > 28, "VIP", "Standard")
    df = pd.DataFrame({
        "ID_Client": np.arange(1001, 1001 + n), "Age": age, "Revenu": revenu,
        "Achats": achats, "Temps_Site": temps, "Depenses": depenses,
        "Region": region, "Satisfaction": satisf, "Categorie_Client": categ})
    df.loc[10:25, "Revenu"] = np.nan
    df.loc[5:12, "Achats"] = np.nan
    return df


def demo_serie():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2019-01-01", periods=72, freq="MS")
    t = np.arange(72)
    saison = 1 + 0.25 * np.sin(2 * np.pi * (t % 12) / 12 - 1.2)
    ventes = (200 + 2.5 * t) * saison + rng.normal(0, 8, 72)
    return pd.DataFrame({"Date": dates, "Ventes": ventes.round(1)})


def demo_contingence():
    """Tableau yeux x cheveux (Snee, 1974) : 592 personnes."""
    return pd.DataFrame({
        "Yeux": ["Marron", "Bleu", "Noisette", "Vert"],
        "Noirs": [68, 20, 15, 5], "Chatains": [119, 84, 54, 29],
        "Roux": [26, 17, 14, 14], "Blonds": [7, 94, 10, 16]})


DEMOS = {"Clients (jeu de démonstration)": demo_clients,
         "Série temporelle mensuelle (démonstration)": demo_serie,
         "Tableau de contingence yeux x cheveux (démonstration)": demo_contingence}


# =============================================================================
# ÉTAT DE SESSION, TYPES DE VARIABLES (rôles) ET JOURNAL
# =============================================================================
ROLES = ["Quantitative", "Qualitative", "Identifiant", "Date"]
ID_NAME = re.compile(r"(^|[^a-z])(id|ident|identifiant|code|matricule|numero|numéro|num|n°|index|key|cle|clé)([^a-z]|$)", re.I)
DATE_LIKE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")


def init_state():
    if "df" not in st.session_state:
        st.session_state.df = demo_clients()
    st.session_state.setdefault("roles", {})
    st.session_state.setdefault("history_logs", [])
    st.session_state.setdefault("pdf_history", [])
    st.session_state.setdefault("authenticated", False)
    st.session_state.setdefault("df_prev", None)
    st.session_state.setdefault("dataset_name", "Clients (jeu de démonstration)")


def log_action(desc):
    st.session_state.history_logs.insert(0, f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {desc}")


def detect_role(s, name):
    n = int(s.notna().sum())
    nun = int(s.nunique(dropna=True))
    ratio = nun / n if n else 0
    name_id = bool(ID_NAME.search(str(name)))
    if pd.api.types.is_datetime64_any_dtype(s):
        return "Date"
    if pd.api.types.is_bool_dtype(s):
        return "Qualitative"
    if pd.api.types.is_numeric_dtype(s):
        if name_id and ratio >= 0.9 and n >= 10:
            return "Identifiant"
        if (pd.api.types.is_integer_dtype(s) and n >= 20 and nun == n
                and s.dropna().is_monotonic_increasing):
            return "Identifiant"
        return "Quantitative"
    sample = s.dropna().astype(str).head(40)
    if len(sample) and sample.map(lambda v: bool(DATE_LIKE.match(v))).mean() > 0.8:
        if pd.to_datetime(s, errors="coerce").notna().mean() > 0.8:
            return "Date"
    if name_id and ratio >= 0.9 and n >= 10:
        return "Identifiant"
    if n >= 30 and ratio > 0.9:
        return "Identifiant"
    conv = pd.to_numeric(s, errors="coerce")
    if n and conv.notna().sum() / n > 0.95:
        return "Quantitative"
    return "Qualitative"


def sync_roles():
    df = st.session_state.df
    old = st.session_state.roles
    st.session_state.roles = {c: (old[c] if old.get(c) in ROLES else detect_role(df[c], c))
                              for c in df.columns}


def commit(new_df, message):
    """Enregistre une modification des données (avec possibilité d'annuler)."""
    st.session_state.df_prev = (st.session_state.df.copy(), dict(st.session_state.roles))
    st.session_state.df = new_df.reset_index(drop=True)
    log_action(message)


def undo():
    if st.session_state.df_prev is not None:
        st.session_state.df, st.session_state.roles = st.session_state.df_prev
        st.session_state.df_prev = None
        log_action("Annulation de la dernière modification des données.")
        return True
    return False


def _label(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def typed_df(df, roles):
    out = df.copy()
    for c, r in roles.items():
        if c not in out:
            continue
        if r == "Quantitative":
            out[c] = pd.to_numeric(out[c], errors="coerce")
        elif r == "Qualitative":
            out[c] = out[c].map(_label)
        elif r == "Date":
            out[c] = pd.to_datetime(out[c], errors="coerce")
    return out


class Ctx:
    """Vue typée des données : les identifiants et dates sont exclus des analyses."""


def get_ctx():
    sync_roles()
    c = Ctx()
    c.raw = st.session_state.df
    c.roles = st.session_state.roles
    c.df = typed_df(c.raw, c.roles)
    cols = list(c.df.columns)
    c.num = [k for k in cols if c.roles[k] == "Quantitative"]
    c.cat = [k for k in cols if c.roles[k] == "Qualitative"]
    c.ids = [k for k in cols if c.roles[k] == "Identifiant"]
    c.dates = [k for k in cols if c.roles[k] == "Date"]
    c.all = cols
    return c


class Halt(Exception):
    """Arrêt propre d'un onglet ou d'une page lorsqu'une condition d'utilisation n'est pas remplie."""


@contextmanager
def guard():
    try:
        yield
    except Halt:
        pass


def guarded(fn):
    @functools.wraps(fn)
    def wrapper():
        st.session_state["_buf"] = []
        st.session_state["_slot"] = None
        with guard():
            fn()
        slot = st.session_state.get("_slot")
        if slot is not None and st.session_state.get("_buf") and fn.__name__ != "page_rapport_word":
            with slot:
                report_controls()
    return wrapper


def need(cond, message):
    """Interrompt l'onglet/la page (les autres onglets restent disponibles)."""
    if not cond:
        callout("fail", message)
        raise Halt()


def editor(data, **kw):
    try:
        return st.data_editor(data, width="stretch", **kw)
    except Exception:
        return st.data_editor(data, use_container_width=True, **kw)


def notify(msg, kind="ok"):
    st.session_state.flash = (kind, msg)


def read_upload(f, sheet=None):
    raw = f.getvalue()
    name = f.name.lower()
    if name.endswith((".csv", ".txt")):
        last = None
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
            except UnicodeDecodeError as e:
                last = e
        raise last
    return pd.read_excel(io.BytesIO(raw), sheet_name=sheet or 0)


def load_dataset(df, name):
    st.session_state.df = df
    st.session_state.roles = {}
    st.session_state.df_prev = None
    st.session_state.dataset_name = name
    log_action(f"Chargement de la base « {name} » ({df.shape[0]} lignes, {df.shape[1]} colonnes).")


# =============================================================================
# ACCUEIL
# =============================================================================
MODULES = [
    ("fa-database", "Données", "Importer, typer (quantitative, qualitative, identifiant, date) et parcourir la base."),
    ("fa-broom", "Nettoyage", "Valeurs manquantes, doublons et valeurs aberrantes, avec des méthodes adaptées au type de variable."),
    ("fa-table-columns", "Lignes & colonnes", "Éditer, supprimer, recoder, transformer et créer des variables."),
    ("fa-magnifying-glass-chart", "Exploration", "Statistiques descriptives, normalité, tableaux d'effectifs."),
    ("fa-chart-column", "Visualisations", "Histogrammes, boîtes, nuages de points, barres, camemberts, corrélations."),
    ("fa-link", "Liaisons", "Choix automatique du test selon les types de variables, avec vérification des conditions."),
    ("fa-scale-balanced", "Inférence", "Intervalles de confiance et tests de conformité (moyenne, proportion)."),
    ("fa-diagram-project", "ACP", "Analyse en composantes principales : KMO, Bartlett, inertie, cercle des corrélations, individus."),
    ("fa-table-cells", "AFC", "Analyse factorielle des correspondances : khi-deux, profils, contributions, plan factoriel."),
    ("fa-sitemap", "Classification", "CAH (Ward), k-means et classification supervisée (logistique, arbre, forêt, k-ppv)."),
    ("fa-chart-line", "Régression", "Régression linéaire multiple et logistique avec diagnostics complets."),
    ("fa-dice", "Sondages", "Tirage (SAS, systématique, stratifié, grappes, PPS) et estimation avec précision."),
    ("fa-timeline", "Séries temporelles", "Décomposition, stationnarité, ACF/PACF, Holt-Winters, ARIMA/SARIMA, prévisions."),
    ("fa-file-word", "Rapport Word", "Ajoutez tableaux, graphiques et interprétations de chaque page, puis générez un document .docx."),
    ("fa-file-pdf", "Rapport PDF", "Synthèse exportable de la session de travail."),
]


def page_accueil():
    d = get_ctx()
    name = st.session_state.user_name
    hello = "Bienvenue" if name == "Utilisateur local" else f"Bienvenue, <b>{name}</b>"
    html(f"""
    <div class="hero">
    <h1>STAT<b>VISION</b> PRO</h1>
    <div class="sub">Analyse statistique, analyse des données, sondages et séries temporelles</div>
    <p style="margin-top:12px">{hello}. Choisissez un module dans le menu pour commencer.
    Base active : <b>{st.session_state.dataset_name}</b>.</p>
    </div>""")
    vboxes([(d.df.shape[0], "Observations", "fa-table-list", "blue"),
            (d.df.shape[1], "Variables", "fa-columns", "green"),
            (len(d.num), "Quantitatives", "fa-hashtag", "purple"),
            (len(d.cat), "Qualitatives", "fa-tags", "orange")])
    section("Modules disponibles", "fa-puzzle-piece")
    cards = "".join(f'<div class="mcard"><div class="h"><i class="fa-solid {i}"></i>{t}</div>'
                    f'<div class="d">{x}</div></div>' for i, t, x in MODULES)
    html(f'<div class="mgrid">{cards}</div>')
    interp("Par où commencer ?",
           "1. Importez votre base dans <b>Données</b> puis vérifiez l'onglet <b>Types de variables</b>.",
           "2. Traitez les valeurs manquantes et aberrantes dans <b>Nettoyage</b>.",
           "3. Explorez, croisez les variables, puis choisissez le module d'analyse adapté.")


# =============================================================================
# DONNÉES
# =============================================================================
def role_hint(s, role):
    n, nun = int(s.notna().sum()), int(s.nunique(dropna=True))
    if role == "Identifiant":
        return "Exclu de tous les calculs statistiques"
    if role == "Quantitative" and pd.api.types.is_numeric_dtype(s) and 0 < nun <= 6:
        return "Peu de valeurs distinctes : s'agit-il de codes ? (envisager Qualitative)"
    if role == "Qualitative" and nun > 20:
        return "Beaucoup de modalités"
    if role == "Date":
        return "Utilisée par le module Séries temporelles"
    return ""


def page_donnees():
    d = get_ctx()
    page_title("Données", "Importer, parcourir et typer les variables", "fa-database")
    vboxes([(d.df.shape[0], "Observations", "fa-table-list", "blue"),
            (d.df.shape[1], "Variables", "fa-columns", "green"),
            (int(d.raw.isna().sum().sum()), "Valeurs manquantes", "fa-circle-question", "orange"),
            (len(d.num), "Quantitatives", "fa-hashtag", "purple"),
            (len(d.cat), "Qualitatives", "fa-tags", "teal"),
            (len(d.ids), "Identifiants", "fa-fingerprint", "red")])

    t_imp, t_vue, t_types, t_fiche = st.tabs(
        ["Importer / exporter", "Parcourir", "Types de variables", "Fiche d'une observation"])

    with t_imp, guard():
        c1, c2 = st.columns(2)
        with c1:
            section("Charger un fichier", "fa-file-arrow-up")
            f = st.file_uploader("CSV, Excel (.xlsx, .xls)", type=["csv", "txt", "xlsx", "xls"])
            sheet = None
            if f is not None and f.name.lower().endswith((".xlsx", ".xls")):
                try:
                    sheet = st.selectbox("Feuille :", pd.ExcelFile(io.BytesIO(f.getvalue())).sheet_names)
                except Exception as e:
                    callout("fail", f"Lecture du classeur impossible : {e}")
            if f is not None and btn("Importer ce fichier", ":material/upload_file:"):
                try:
                    new = read_upload(f, sheet)
                    if new.shape[1] < 1 or new.shape[0] < 1:
                        callout("fail", "Le fichier est vide.")
                    else:
                        new.columns = [str(c).strip() for c in new.columns]
                        load_dataset(new, f.name)
                        notify(f"Fichier « {f.name} » importé : {new.shape[0]} lignes, {new.shape[1]} colonnes. "
                               "Vérifiez les types de variables.")
                        st.rerun()
                except Exception as e:
                    callout("fail", f"Erreur d'importation : {e}")
        with c2:
            section("Jeux de démonstration", "fa-flask")
            choice = st.selectbox("Jeu de données :", list(DEMOS))
            if btn("Charger le jeu de démonstration", ":material/science:"):
                load_dataset(DEMOS[choice](), choice)
                notify(f"Jeu « {choice} » chargé.")
                st.rerun()

        section("Exporter et annuler", "fa-download")
        e1, e2, e3 = st.columns(3)
        csv = d.raw.to_csv(index=False).encode("utf-8-sig")
        with e1:
            btn("Télécharger en CSV", ":material/download:", kind="download", data=csv,
                file_name=f"base_{datetime.now():%Y%m%d_%H%M%S}.csv", mime="text/csv")
        with e2:
            bio = io.BytesIO()
            d.raw.to_excel(bio, index=False)
            btn("Télécharger en Excel", ":material/download:", kind="download", data=bio.getvalue(),
                file_name=f"base_{datetime.now():%Y%m%d_%H%M%S}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with e3:
            if btn("Annuler la dernière modification", ":material/undo:", disabled=st.session_state.df_prev is None):
                undo()
                notify("Dernière modification annulée.", "info")
                st.rerun()

    with t_vue, guard():
        c1, c2, c3 = st.columns([2, 2, 1])
        q = c1.text_input("Rechercher (mot-clé) :")
        sort_col = c2.selectbox("Trier par :", ["(aucun)"] + d.all)
        asc = c3.radio("Ordre :", ["Croissant", "Décroissant"], horizontal=True) == "Croissant"
        view = d.raw
        if q:
            mask = view.astype(str).apply(lambda s: s.str.contains(q, case=False, na=False)).any(axis=1)
            view = view[mask]
        if sort_col != "(aucun)":
            view = view.sort_values(sort_col, ascending=asc)
        st.caption(f"{len(view)} ligne(s) affichée(s) sur {len(d.raw)}")
        show_df(view, capture=False)

    with t_types, guard():
        section("Rôle de chaque variable", "fa-tags")
        callout("info", "Le rôle décide des calculs autorisés : <b>Quantitative</b> (moyenne, corrélation, ACP, régression…), "
                "<b>Qualitative</b> (effectifs, khi-deux, AFC…), <b>Identifiant</b> (exclu de tous les calculs : "
                "une moyenne d'identifiants n'a aucun sens) et <b>Date</b> (séries temporelles). "
                "Corrigez ici les détections automatiques, par exemple un code 0/1 à passer en Qualitative.")
        info = pd.DataFrame({
            "Variable": d.all,
            "Rôle": [d.roles[c] for c in d.all],
            "Type brut": [str(d.raw[c].dtype) for c in d.all],
            "Modalités distinctes": [int(d.raw[c].nunique(dropna=True)) for c in d.all],
            "Manquantes": [int(d.raw[c].isna().sum()) for c in d.all],
            "Exemple": [str(d.raw[c].dropna().iloc[0]) if d.raw[c].notna().any() else "" for c in d.all],
            "Remarque": [role_hint(d.raw[c], d.roles[c]) for c in d.all]})
        edited = editor(
            info, hide_index=True, key="roles_editor",
            column_config={"Rôle": st.column_config.SelectboxColumn("Rôle", options=ROLES, required=True)},
            disabled=[c for c in info.columns if c != "Rôle"])
        if btn("Appliquer les rôles", ":material/check:"):
            new_roles, problems = dict(d.roles), []
            for _, r in edited.iterrows():
                c, role = r["Variable"], r["Rôle"]
                if role == d.roles[c]:
                    continue
                s, n = d.raw[c], max(int(d.raw[c].notna().sum()), 1)
                if role == "Quantitative":
                    lost = (pd.to_numeric(s, errors="coerce").isna() & s.notna()).sum() / n
                    if lost > 0.2:
                        problems.append(f"« {c} » : {lost:.0%} des valeurs ne sont pas numériques, rôle refusé.")
                        continue
                if role == "Date":
                    lost = (pd.to_datetime(s, errors="coerce").isna() & s.notna()).sum() / n
                    if lost > 0.2:
                        problems.append(f"« {c} » : {lost:.0%} des valeurs ne sont pas des dates, rôle refusé.")
                        continue
                new_roles[c] = role
            st.session_state.roles = new_roles
            log_action("Mise à jour des rôles des variables.")
            for p in problems:
                callout("fail", p)
            if not problems:
                notify("Rôles appliqués.")
                st.rerun()

    with t_fiche, guard():
        if len(d.raw) == 0:
            callout("warn", "La base est vide.")
        else:
            idx = st.number_input("Numéro de ligne (0 = première) :", 0, len(d.raw) - 1, 0, 1)
            row = d.raw.iloc[int(idx)]
            fiche = pd.DataFrame({"Variable": row.index, "Valeur": row.astype(str).values,
                                  "Rôle": [d.roles[c] for c in row.index]})
            section(f"Fiche d'identité de la ligne n° {int(idx)}", "fa-id-card")
            show_df(fiche, hide_index=True, capture=False)


# =============================================================================
# NETTOYAGE
# =============================================================================
def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile(.25), s.quantile(.75)
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def page_nettoyage():
    d = get_ctx()
    page_title("Nettoyage", "Valeurs manquantes, doublons et valeurs aberrantes", "fa-broom")
    t_na, t_dup, t_out = st.tabs(["Valeurs manquantes", "Doublons", "Valeurs aberrantes"])

    with t_na, guard():
        miss = d.raw.isna().sum()
        tbl = pd.DataFrame({"Variable": d.all, "Rôle": [d.roles[c] for c in d.all],
                            "Manquantes": [int(miss[c]) for c in d.all],
                            "% manquant": [round(100 * miss[c] / max(len(d.raw), 1), 1) for c in d.all]})
        show_df(tbl, hide_index=True)
        cols_m = [c for c in d.all if miss[c] > 0]
        if not cols_m:
            callout("ok", "Aucune valeur manquante dans la base.")
        else:
            c = st.selectbox("Variable à traiter :", cols_m)
            role, pct = d.roles[c], miss[c] / len(d.raw)
            s = d.df[c]
            checks = [("info", f"Rôle de la variable : <b>{role}</b> ; {int(miss[c])} valeur(s) manquante(s) ({pct:.1%}).")]
            if pct > 0.4:
                checks.append(("warn", "Plus de 40 % de valeurs manquantes : une imputation fragile, "
                                       "envisagez de supprimer la variable."))
            if role == "Quantitative":
                sk = s.skew()
                lo, hi = iqr_bounds(s.dropna())
                n_out = int(((s < lo) | (s > hi)).sum())
                if abs(sk) < 0.5 and n_out == 0:
                    checks.append(("ok", "Distribution symétrique sans valeur aberrante : la <b>moyenne</b> convient."))
                else:
                    checks.append(("warn", f"Asymétrie ({sk:.2f}) ou valeurs aberrantes ({n_out}) : "
                                           "préférez la <b>médiane</b>, plus robuste."))
                methods = ["Moyenne", "Médiane", "Constante", "Supprimer les lignes"]
            elif role == "Qualitative":
                methods = ["Mode (modalité la plus fréquente)", "Nouvelle modalité", "Supprimer les lignes"]
            else:
                checks.append(("warn", "Un identifiant ou une date ne s'impute pas : seule la suppression est proposée."))
                methods = ["Supprimer les lignes"]
            conditions(checks)
            m = st.radio("Méthode :", methods)
            const = None
            if m == "Constante":
                const = st.number_input("Valeur de remplacement :", value=0.0)
            if m == "Nouvelle modalité":
                const = st.text_input("Libellé de la modalité :", "Inconnu")
            if btn("Appliquer", ":material/auto_fix_high:", key="apply_na"):
                new = d.raw.copy()
                if m == "Moyenne":
                    new[c] = s.fillna(s.mean())
                elif m == "Médiane":
                    new[c] = s.fillna(s.median())
                elif m == "Constante":
                    new[c] = s.fillna(const)
                elif m.startswith("Mode"):
                    new[c] = s.fillna(s.mode().iloc[0])
                elif m == "Nouvelle modalité":
                    new[c] = s.fillna(const or "Inconnu")
                else:
                    new = new[new[c].notna()]
                commit(new, f"Valeurs manquantes de « {c} » traitées : {m}.")
                notify(f"Traitement appliqué à « {c} » ({m}).")
                st.rerun()

    with t_dup, guard():
        ignore_id = st.checkbox("Ignorer les identifiants pour détecter les doublons", value=True)
        subset = [c for c in d.all if not (ignore_id and c in d.ids)]
        dup = d.raw.duplicated(subset=subset, keep="first")
        vboxes([(int(dup.sum()), "Lignes en double", "fa-clone", "orange"),
                (len(d.raw) - int(dup.sum()), "Lignes uniques", "fa-check", "green")])
        if dup.sum() == 0:
            callout("ok", "Aucun doublon détecté.")
        else:
            show_df(d.raw[dup].head(200), capture=False)
            if btn("Supprimer les doublons (garder la première occurrence)", ":material/delete:"):
                commit(d.raw[~dup], f"Suppression de {int(dup.sum())} doublon(s).")
                notify(f"{int(dup.sum())} doublon(s) supprimé(s).")
                st.rerun()

    with t_out, guard():
        if not d.num:
            callout("fail", "Aucune variable quantitative : les valeurs aberrantes ne se détectent que sur des mesures.")
        else:
            v = st.selectbox("Variable quantitative :", d.num)
            s = d.df[v].dropna()
            meth = st.radio("Méthode de détection :", ["IQR de Tukey (1,5 × IQR)", "Score Z (|z| > 3)"], horizontal=True)
            checks = []
            if len(s) < 10:
                checks.append(("fail", "Moins de 10 observations : détection non fiable."))
            if meth.startswith("Score") and abs(s.skew()) > 1:
                checks.append(("warn", "Distribution très asymétrique : le score Z est peu adapté, préférez l'IQR."))
            if s.std() == 0:
                checks.append(("fail", "Variance nulle : aucune valeur aberrante possible."))
            ok = conditions(checks) if checks else True
            if ok:
                lo, hi = iqr_bounds(s) if meth.startswith("IQR") else (s.mean() - 3 * s.std(), s.mean() + 3 * s.std())
                mask = (d.df[v] < lo) | (d.df[v] > hi)
                vboxes([(int(mask.sum()), "Valeurs aberrantes", "fa-triangle-exclamation", "red"),
                        (fmt(lo, 2), "Borne inférieure", "fa-arrow-down", "blue"),
                        (fmt(hi, 2), "Borne supérieure", "fa-arrow-up", "blue")])
                show_fig(px.box(d.df, y=v, points="outliers", title=f"Boîte à moustaches de {v}"))
                if mask.sum() > 0:
                    treat = st.radio("Traitement :", ["Supprimer les lignes", "Plafonner aux bornes (winsorisation)",
                                                      "Remplacer par la médiane", "Remplacer par la moyenne",
                                                      "Mettre en valeur manquante"])
                    if btn("Exécuter le traitement", ":material/build:", key="apply_out"):
                        new, col = d.raw.copy(), d.df[v].copy()
                        if treat.startswith("Supprimer"):
                            new = new[~mask.fillna(False)]
                        else:
                            if treat.startswith("Plafonner"):
                                col = col.clip(lo, hi)
                            elif treat.endswith("médiane"):
                                col[mask] = s.median()
                            elif treat.endswith("moyenne"):
                                col[mask] = s.mean()
                            else:
                                col[mask] = np.nan
                            new[v] = col
                        commit(new, f"Valeurs aberrantes de « {v} » ({int(mask.sum())}) : {treat}.")
                        notify(f"{int(mask.sum())} valeur(s) aberrante(s) traitée(s) sur « {v} ».")
                        st.rerun()
                else:
                    callout("ok", "Aucune valeur aberrante avec cette méthode.")


# =============================================================================
# LIGNES & COLONNES
# =============================================================================
def page_lignes_colonnes():
    d = get_ctx()
    page_title("Lignes & colonnes", "Éditer, recoder, transformer et créer des variables", "fa-table-columns")
    t_col, t_row, t_calc, t_trans = st.tabs(
        ["Colonnes", "Lignes", "Nouvelle variable (calculateur)", "Transformations"])

    with t_col, guard():
        section("Supprimer des colonnes", "fa-trash")
        drop = st.multiselect("Colonnes à supprimer :", d.all)
        if btn("Supprimer la sélection", ":material/delete:", key="dropcols") and drop:
            if len(drop) >= len(d.all):
                callout("fail", "Impossible de supprimer toutes les colonnes.")
            else:
                commit(d.raw.drop(columns=drop), f"Suppression des colonnes : {', '.join(drop)}.")
                notify("Colonnes supprimées.")
                st.rerun()
        section("Renommer une colonne", "fa-pen")
        old = st.selectbox("Colonne :", d.all, key="ren_old")
        new_name = st.text_input("Nouveau nom :", old).strip()
        if btn("Renommer", ":material/edit:", key="rename"):
            if not new_name:
                callout("fail", "Le nom ne peut pas être vide.")
            elif new_name != old and new_name in d.all:
                callout("fail", "Ce nom existe déjà.")
            else:
                role = d.roles[old]
                commit(d.raw.rename(columns={old: new_name}), f"Colonne « {old} » renommée en « {new_name} ».")
                st.session_state.roles[new_name] = role
                notify("Colonne renommée.")
                st.rerun()

    with t_row, guard():
        section("Supprimer des lignes selon une condition", "fa-filter")
        c1, c2, c3 = st.columns(3)
        col = c1.selectbox("Variable :", d.all, key="f_col")
        is_num = d.roles[col] == "Quantitative"
        ops = ["=", "≠", ">", "≥", "<", "≤"] if is_num else ["=", "≠", "contient"]
        op = c2.selectbox("Opérateur :", ops)
        val = c3.text_input("Valeur :")
        mask = None
        if val != "":
            try:
                if is_num:
                    x, s = float(val.replace(",", ".")), d.df[col]
                    mask = {"=": s == x, "≠": s != x, ">": s > x, "≥": s >= x, "<": s < x, "≤": s <= x}[op]
                else:
                    s = d.raw[col].astype(str)
                    mask = {"=": s == val, "≠": s != val, "contient": s.str.contains(val, case=False, na=False)}[op]
            except ValueError:
                callout("fail", "La variable est quantitative : saisissez un nombre.")
        if mask is not None:
            callout("info", f"<b>{int(mask.sum())}</b> ligne(s) correspondent à la condition.")
            if mask.sum() and btn("Supprimer ces lignes", ":material/delete:", key="delrows"):
                commit(d.raw[~mask], f"Suppression de {int(mask.sum())} ligne(s) : {col} {op} {val}.")
                notify(f"{int(mask.sum())} ligne(s) supprimée(s).")
                st.rerun()
        section("Éditer la base (modifier, ajouter, supprimer des lignes)", "fa-table")
        if len(d.raw) > 3000:
            callout("warn", "Base volumineuse (plus de 3000 lignes) : l'édition directe est désactivée.")
        else:
            callout("info", "Pour ajouter une ligne, remplissez la dernière ligne vide du tableau. "
                            "Les cases laissées vides restent des valeurs manquantes (aucune valeur factice n'est inventée).")
            edited = editor(d.raw, num_rows="dynamic", key="grid_editor")
            if btn("Enregistrer les modifications", ":material/save:", key="save_grid"):
                commit(edited, "Modification de la base via l'éditeur.")
                notify("Modifications enregistrées.")
                st.rerun()

    with t_calc, guard():
        if not d.num:
            callout("fail", "Aucune variable quantitative : le calculateur n'opère que sur des mesures "
                            "(les identifiants et variables qualitatives sont exclus).")
        else:
            a = st.selectbox("Variable A :", d.num, key="calc_a")
            op = st.selectbox("Opération :", ["A + B", "A − B", "A × B", "A ÷ B", "log(A)", "racine carrée de A", "A au carré"])
            b, k = None, None
            if "B" in op:
                mode = st.radio("B est :", ["une variable quantitative", "une constante"], horizontal=True)
                if mode.startswith("une var"):
                    b = st.selectbox("Variable B :", d.num, key="calc_b")
                else:
                    k = st.number_input("Constante B :", value=1.0)
            name = st.text_input("Nom de la nouvelle variable :", "Nouvelle_Variable").strip()
            sa = d.df[a]
            sb = d.df[b] if b else k
            checks = []
            if not name or name in d.all:
                checks.append(("fail", "Nom vide ou déjà utilisé."))
            if op == "log(A)" and (sa.dropna() <= 0).any():
                checks.append(("fail", "log(A) exige des valeurs strictement positives."))
            if op == "racine carrée de A" and (sa.dropna() < 0).any():
                checks.append(("fail", "La racine carrée exige des valeurs positives ou nulles."))
            if op == "A ÷ B" and ((sb == 0).any() if b else k == 0):
                checks.append(("warn", "B contient des zéros : les divisions par zéro donneront une valeur manquante."))
            if checks:
                ok = conditions(checks)
            else:
                ok = True
            if ok and btn("Créer la variable", ":material/add_circle:", key="mk_var"):
                with np.errstate(all="ignore"):
                    res = {"A + B": lambda: sa + sb, "A − B": lambda: sa - sb, "A × B": lambda: sa * sb,
                           "A ÷ B": lambda: sa / sb, "log(A)": lambda: np.log(sa),
                           "racine carrée de A": lambda: np.sqrt(sa), "A au carré": lambda: sa ** 2}[op]()
                res = res.replace([np.inf, -np.inf], np.nan)
                new = d.raw.copy()
                new[name] = res
                commit(new, f"Création de la variable « {name} » ({op}, A = {a}).")
                st.session_state.roles[name] = "Quantitative"
                notify(f"Variable « {name} » créée.")
                st.rerun()

    with t_trans, guard():
        c1, c2 = st.columns(2)
        with c1:
            section("Standardisation et log", "fa-wand-magic-sparkles")
            if not d.num:
                callout("fail", "Aucune variable quantitative.")
            else:
                v = st.selectbox("Variable :", d.num, key="tr_v")
                tr = st.radio("Transformation :", ["Centrer-réduire (z)", "Logarithme népérien"])
                s = d.df[v]
                if tr.startswith("Centrer") and s.std() == 0:
                    callout("fail", "Écart-type nul : standardisation impossible.")
                elif tr.startswith("Log") and (s.dropna() <= 0).any():
                    callout("fail", "Le logarithme exige des valeurs strictement positives.")
                elif btn("Ajouter la variable transformée", ":material/add_circle:", key="tr_go"):
                    nn = f"{v}_z" if tr.startswith("Centrer") else f"{v}_log"
                    if nn in d.all:
                        callout("fail", f"La colonne « {nn} » existe déjà.")
                    else:
                        new = d.raw.copy()
                        new[nn] = (s - s.mean()) / s.std() if tr.startswith("Centrer") else np.log(s)
                        commit(new, f"Transformation de « {v} » : {tr}.")
                        st.session_state.roles[nn] = "Quantitative"
                        notify(f"Variable « {nn} » ajoutée.")
                        st.rerun()
        with c2:
            section("Découper en classes", "fa-layer-group")
            if not d.num:
                callout("fail", "Aucune variable quantitative.")
            else:
                v = st.selectbox("Variable à découper :", d.num, key="cl_v")
                mode = st.radio("Méthode :", ["Quantiles (effectifs égaux)", "Amplitudes égales"])
                k = st.slider("Nombre de classes :", 2, 10, 4)
                s = d.df[v]
                if s.nunique() < k:
                    callout("fail", "Moins de valeurs distinctes que de classes demandées.")
                elif btn("Créer la variable qualitative", ":material/add_circle:", key="cl_go"):
                    nn = f"{v}_classe"
                    if nn in d.all:
                        callout("fail", f"La colonne « {nn} » existe déjà.")
                    else:
                        cut = (pd.qcut(s, k, duplicates="drop") if mode.startswith("Quantiles")
                               else pd.cut(s, k)).astype(str).replace("nan", np.nan)
                        new = d.raw.copy()
                        new[nn] = cut
                        commit(new, f"Découpage de « {v} » en {k} classes ({mode}).")
                        st.session_state.roles[nn] = "Qualitative"
                        notify(f"Variable « {nn} » créée.")
                        st.rerun()


# =============================================================================
# OUTILS STATISTIQUES COMMUNS
# =============================================================================
def shapiro_p(x):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan
    if len(x) > 5000:
        x = np.random.default_rng(0).choice(x, 5000, replace=False)
    return float(stats.shapiro(x).pvalue)


def strength(r):
    a = abs(r)
    return ("négligeable" if a < .1 else "faible" if a < .3 else "modérée" if a < .5
            else "forte" if a < .7 else "très forte")


def describe_num(s):
    s = s.dropna()
    n = len(s)
    m, sd = s.mean(), s.std()
    return {"Effectif": n, "Moyenne": m, "Médiane": s.median(), "Écart-type": sd, "Variance": s.var(),
            "Minimum": s.min(), "1er quartile": s.quantile(.25), "3e quartile": s.quantile(.75),
            "Maximum": s.max(), "IQR": s.quantile(.75) - s.quantile(.25),
            "Coef. de variation": (sd / m if m > 0 else np.nan),
            "Asymétrie (skewness)": s.skew(), "Aplatissement (excès)": s.kurt()}


# =============================================================================
# EXPLORATION
# =============================================================================
def page_exploration():
    d = get_ctx()
    page_title("Exploration", "Statistiques descriptives univariées", "fa-magnifying-glass-chart")
    need(d.num or d.cat, "Aucune variable analysable : toutes les colonnes sont des identifiants ou des dates. "
                         "Corrigez les rôles dans <b>Données › Types de variables</b>.")
    t_uni, t_glob = st.tabs(["Une variable", "Tableau récapitulatif"])

    with t_uni, guard():
        v = st.selectbox("Variable :", d.num + d.cat, format_func=lambda c: f"{c}  ({d.roles[c].lower()})")
        if d.ids:
            st.caption("Variables exclues (identifiants) : " + ", ".join(d.ids))
        if v in d.num:
            s = d.df[v].dropna()
            need(len(s) >= 2, "Moins de 2 valeurs observées : statistiques impossibles.")
            st_ = describe_num(s)
            vboxes([(fmt(st_["Moyenne"], 2), "Moyenne", "fa-bullseye", "blue"),
                    (fmt(st_["Médiane"], 2), "Médiane", "fa-grip-lines", "green"),
                    (fmt(st_["Écart-type"], 2), "Écart-type", "fa-arrows-left-right", "purple"),
                    (fmt(st_["IQR"], 2), "Intervalle interquartile", "fa-ruler-horizontal", "teal")])
            nun = s.nunique()
            checks = []
            if nun <= 6:
                checks.append(("warn", f"Seulement {nun} valeurs distinctes : variable discrète ou codée. "
                                       "Si ce sont des catégories, passez-la en Qualitative."))
            if d.raw[v].isna().any():
                checks.append(("info", f"{int(d.raw[v].isna().sum())} valeur(s) manquante(s) ignorée(s) dans les calculs."))
            sp = shapiro_p(s)
            if np.isnan(sp):
                checks.append(("warn", "Test de Shapiro-Wilk impossible (moins de 3 valeurs ou variance nulle)."))
            elif sp < .05:
                checks.append(("warn", f"Normalité rejetée (Shapiro-Wilk, p = {pfmt(sp)}) : privilégiez médiane et IQR."))
            else:
                checks.append(("ok", f"Normalité non rejetée (Shapiro-Wilk, p = {pfmt(sp)})."))
            conditions(checks, "Contrôles préalables")

            c1, c2 = st.columns(2)
            with c1:
                show_fig(px.histogram(d.df, x=v, marginal="box", title=f"Distribution de {v}"))
            with c2:
                th = stats.probplot(s, dist="norm")
                fig = go.Figure()
                fig.add_scatter(x=th[0][0], y=th[0][1], mode="markers", name="Données", marker=dict(color=BLUE))
                fig.add_scatter(x=th[0][0], y=th[1][1] + th[1][0] * th[0][0], mode="lines", name="Droite normale",
                                line=dict(color=RED))
                fig.update_layout(title=f"Diagramme quantile-quantile (QQ-plot) de {v}",
                                  xaxis_title="Quantiles théoriques", yaxis_title="Quantiles observés")
                show_fig(fig)
            show_df(pd.DataFrame({"Statistique": list(st_), "Valeur": [fmt(x, 3) if isinstance(x, float) else str(x)
                                                                      for x in st_.values()]}), hide_index=True)
            mean, med, sd = st_["Moyenne"], st_["Médiane"], st_["Écart-type"]
            cv = st_["Coef. de variation"]
            sk = st_["Asymétrie (skewness)"]
            cv_txt = ("non défini (la moyenne n'est pas strictement positive)" if np.isnan(cv) else
                      f"{cv:.1%}, soit une variabilité {'faible (échantillon homogène)' if cv < .15 else 'modérée' if cv < .30 else 'forte (échantillon hétérogène)'}")
            interp(f"Interprétation de {v}",
                   f"<b>Tendance centrale.</b> Moyenne {fmt(mean, 2)} et médiane {fmt(med, 2)} : "
                   + ("l'écart notable révèle une asymétrie." if abs(mean - med) > .2 * sd else "valeurs proches, distribution plutôt symétrique."),
                   f"<b>Dispersion.</b> Écart-type {fmt(sd, 2)}, IQR {fmt(st_['IQR'], 2)}, coefficient de variation {cv_txt}.",
                   f"<b>Forme.</b> Asymétrie {sk:.2f} : "
                   + ("étalement vers les grandes valeurs." if sk > .5 else "étalement vers les petites valeurs." if sk < -.5 else "forme sensiblement symétrique.")
                   + f" Aplatissement (excès) {st_['Aplatissement (excès)']:.2f}.")
        else:
            s = d.df[v].dropna()
            need(len(s) >= 1, "Aucune valeur observée.")
            vc = s.value_counts()
            tab = pd.DataFrame({"Modalité": vc.index, "Effectif": vc.values,
                                "Fréquence (%)": (100 * vc.values / vc.sum()).round(2)})
            tab["Fréquence cumulée (%)"] = tab["Fréquence (%)"].cumsum().round(2)
            vboxes([(len(s), "Observations", "fa-list-ol", "blue"), (len(vc), "Modalités", "fa-tags", "green"),
                    (str(vc.index[0]), "Mode", "fa-crown", "orange"), (f"{100 * vc.iloc[0] / vc.sum():.1f} %", "Part du mode", "fa-percent", "purple")])
            checks = []
            if len(vc) > 20:
                checks.append(("warn", f"{len(vc)} modalités : regroupez les modalités rares pour une analyse lisible."))
            rare = int((vc / vc.sum() < .05).sum())
            if rare:
                checks.append(("info", f"{rare} modalité(s) représentent moins de 5 % des observations."))
            if len(vc) == 1:
                checks.append(("warn", "Une seule modalité : la variable est constante."))
            if checks:
                conditions(checks, "Contrôles préalables")
            c1, c2 = st.columns(2)
            with c1:
                show_df(tab, hide_index=True)
            with c2:
                top = tab.head(20)
                show_fig(px.bar(top, x="Effectif", y="Modalité", orientation="h", title=f"Effectifs de {v}")
                         .update_yaxes(autorange="reversed"))
            interp(f"Interprétation de {v}",
                   f"La modalité dominante est <b>« {vc.index[0]} »</b> avec {vc.iloc[0]} observations "
                   f"({100 * vc.iloc[0] / vc.sum():.1f} %). La variable compte <b>{len(vc)}</b> modalité(s).")

    with t_glob, guard():
        if d.num:
            section("Variables quantitatives", "fa-hashtag")
            rows = []
            for c in d.num:
                s = d.df[c].dropna()
                if len(s) >= 2:
                    x = describe_num(s)
                    rows.append({"Variable": c, "n": x["Effectif"], "Manquantes": int(d.raw[c].isna().sum()),
                                 "Moyenne": x["Moyenne"], "Écart-type": x["Écart-type"], "Min": x["Minimum"],
                                 "Q1": x["1er quartile"], "Médiane": x["Médiane"], "Q3": x["3e quartile"],
                                 "Max": x["Maximum"], "CV": x["Coef. de variation"], "Asymétrie": x["Asymétrie (skewness)"]})
            show_df(pd.DataFrame(rows).round(3), hide_index=True)
        if d.cat:
            section("Variables qualitatives", "fa-tags")
            rows = []
            for c in d.cat:
                vc = d.df[c].value_counts()
                if len(vc):
                    rows.append({"Variable": c, "n": int(vc.sum()), "Manquantes": int(d.raw[c].isna().sum()),
                                 "Modalités": len(vc), "Mode": vc.index[0], "% du mode": round(100 * vc.iloc[0] / vc.sum(), 1)})
            show_df(pd.DataFrame(rows), hide_index=True)
        if d.ids or d.dates:
            callout("info", "Exclues des statistiques : "
                    + ", ".join([f"{c} (identifiant)" for c in d.ids] + [f"{c} (date)" for c in d.dates]))


# =============================================================================
# VISUALISATIONS
# =============================================================================
def page_visualisations():
    d = get_ctx()
    page_title("Visualisations", "Graphiques interactifs adaptés au type de variable", "fa-chart-column")
    kinds = ["Histogramme", "Boîte à moustaches", "Nuage de points", "Diagramme en barres", "Camembert",
             "Matrice de corrélation", "Croisement de deux qualitatives"]
    g = st.selectbox("Type de graphique :", kinds)

    def few_cat(max_mod):
        return [c for c in d.cat if d.df[c].nunique() <= max_mod]

    if g == "Histogramme":
        need(d.num, "Il faut au moins une variable quantitative.")
        v = st.selectbox("Variable quantitative :", d.num)
        grp = st.selectbox("Distinguer selon (optionnel) :", ["(aucune)"] + few_cat(8))
        bins = st.slider("Nombre de classes :", 5, 60, 20)
        fig = px.histogram(d.df, x=v, nbins=bins, marginal="rug", color=None if grp == "(aucune)" else grp,
                           barmode="overlay", opacity=.75, title=f"Histogramme de {v}")
        show_fig(fig)
        interp("Lecture", f"L'histogramme montre où se concentrent les valeurs de <b>{v}</b> (mode) et comment elles s'étalent. "
                          "Le nombre de classes modifie l'aspect : testez plusieurs valeurs.")
    elif g == "Boîte à moustaches":
        need(d.num, "Il faut au moins une variable quantitative.")
        v = st.selectbox("Variable quantitative :", d.num)
        grp = st.selectbox("Grouper par (optionnel) :", ["(aucune)"] + few_cat(15))
        fig = px.box(d.df, y=v, x=None if grp == "(aucune)" else grp, color=None if grp == "(aucune)" else grp,
                     points="outliers", title=f"Boîte à moustaches de {v}")
        show_fig(fig)
        interp("Lecture", "La boîte va du 1er au 3e quartile, la barre centrale est la médiane. Les moustaches s'étendent "
                          "jusqu'à 1,5 × IQR ; les points au-delà sont des valeurs atypiques.")
    elif g == "Nuage de points":
        need(len(d.num) >= 2, "Il faut au moins deux variables quantitatives.")
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("Axe X :", d.num)
        y = c2.selectbox("Axe Y :", [c for c in d.num if c != x])
        col = c3.selectbox("Couleur (optionnel) :", ["(aucune)"] + few_cat(8))
        t = d.df[[x, y] + ([] if col == "(aucune)" else [col])].dropna()
        need(len(t) >= 3, "Moins de 3 observations complètes.")
        fig = px.scatter(t, x=x, y=y, color=None if col == "(aucune)" else col, trendline="ols",
                         title=f"{y} en fonction de {x}")
        show_fig(fig)
        r = t[x].corr(t[y])
        interp("Lecture", f"Corrélation linéaire de Pearson : <b>{r:.3f}</b> ({strength(r)}). "
                          "La droite est l'ajustement des moindres carrés ; vérifiez que le nuage est bien linéaire.")
    elif g == "Diagramme en barres":
        need(d.cat, "Il faut au moins une variable qualitative.")
        v = st.selectbox("Variable qualitative :", d.cat)
        vc = d.df[v].value_counts().reset_index()
        vc.columns = [v, "Effectif"]
        if len(vc) > 20:
            callout("warn", f"{len(vc)} modalités : seules les 20 plus fréquentes sont affichées.")
            vc = vc.head(20)
        show_fig(px.bar(vc, x=v, y="Effectif", color=v, title=f"Effectifs de {v}"))
    elif g == "Camembert":
        need(d.cat, "Il faut au moins une variable qualitative.")
        v = st.selectbox("Variable qualitative :", d.cat)
        vc = d.df[v].value_counts()
        if len(vc) > 8:
            callout("warn", "Plus de 8 modalités : un camembert devient illisible. Les modalités au-delà des 7 plus "
                            "fréquentes sont regroupées sous « Autres ».")
            vc = pd.concat([vc.head(7), pd.Series({"Autres": vc.iloc[7:].sum()})])
        show_fig(px.pie(names=vc.index, values=vc.values, hole=.35, title=f"Répartition de {v}"))
    elif g == "Matrice de corrélation":
        need(len(d.num) >= 2, "Il faut au moins deux variables quantitatives.")
        sel = st.multiselect("Variables :", d.num, default=d.num[:10])
        meth = st.radio("Coefficient :", ["pearson", "spearman"], horizontal=True,
                        format_func=lambda m: "Pearson (linéaire)" if m == "pearson" else "Spearman (rangs, robuste)")
        need(len(sel) >= 2, "Sélectionnez au moins deux variables.")
        cm = d.df[sel].corr(method=meth)
        show_fig(px.imshow(cm, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                           title="Matrice de corrélation"))
        pairs = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool)).stack()
        if len(pairs):
            top = pairs.abs().idxmax()
            interp("Lecture", f"La liaison la plus forte est entre <b>{top[0]}</b> et <b>{top[1]}</b> "
                              f"(r = {pairs[top]:.2f}). Des variables très corrélées (|r| &gt; 0,8) risquent de poser des "
                              "problèmes de colinéarité en régression.")
    else:
        need(len(d.cat) >= 2, "Il faut au moins deux variables qualitatives.")
        c1, c2 = st.columns(2)
        a = c1.selectbox("Variable 1 :", d.cat)
        b = c2.selectbox("Variable 2 :", [c for c in d.cat if c != a])
        mode = st.radio("Affichage :", ["Effectifs", "Pourcentages par modalité de la variable 1"], horizontal=True)
        t = d.df[[a, b]].dropna()
        fig = px.histogram(t, x=a, color=b, barmode="group" if mode == "Effectifs" else "relative",
                           barnorm=None if mode == "Effectifs" else "percent", title=f"{b} selon {a}")
        show_fig(fig)


# =============================================================================
# LIAISONS BIVARIÉES
# =============================================================================
def liaison_nn(d, x, y):
    t = d.df[[x, y]].dropna()
    n = len(t)
    checks = []
    if n < 3:
        conditions([("fail", "Moins de 3 observations complètes : calcul impossible.")])
        return
    if t[x].std() == 0 or t[y].std() == 0:
        conditions([("fail", "Une des variables est constante : corrélation non définie.")])
        return
    checks.append(("ok" if n >= 30 else "warn", f"{n} observations complètes" + ("." if n >= 30 else " (moins de 30 : résultats peu stables).")))
    normal = True
    for v in (x, y):
        p = shapiro_p(t[v])
        if not np.isnan(p) and p < .05:
            normal = False
            checks.append(("warn", f"{v} s'écarte de la normalité (Shapiro p = {pfmt(p)}) : le coefficient de Spearman est plus sûr."))
    if normal:
        checks.append(("ok", "Normalité non rejetée pour les deux variables : Pearson est approprié."))
    checks.append(("info", "Pearson mesure une liaison <b>linéaire</b> : contrôlez la forme du nuage ci-dessous."))
    conditions(checks)
    r, p = stats.pearsonr(t[x], t[y])
    rho, ps = stats.spearmanr(t[x], t[y])
    vboxes([(f"{r:.3f}", "Pearson (r)", "fa-arrow-trend-up", "blue"), (pfmt(p), "p-value Pearson", "fa-flask", "purple"),
            (f"{rho:.3f}", "Spearman (rho)", "fa-ranking-star", "green"), (pfmt(ps), "p-value Spearman", "fa-flask", "teal")])
    show_fig(px.scatter(t, x=x, y=y, trendline="ols", title=f"{y} en fonction de {x}"))
    main_r, main_p, name = (r, p, "Pearson") if normal else (rho, ps, "Spearman")
    interp("Interprétation de la liaison linéaire/monotone",
           f"Coefficient de {name} : <b>{main_r:.3f}</b>, liaison <b>{strength(main_r)}</b> "
           f"{'positive' if main_r > 0 else 'négative'}.",
           f"p-value = {pfmt(main_p)} : {'liaison statistiquement significative au seuil de 5 %.' if main_p < .05 else 'pas de liaison démontrée au seuil de 5 %.'}",
           "Une corrélation n'établit pas une causalité.")


def liaison_cc(d, a, b):
    t = d.df[[a, b]].dropna()
    ct = pd.crosstab(t[a], t[b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        conditions([("fail", "Chaque variable doit avoir au moins 2 modalités observées.")])
        return
    n = ct.values.sum()
    chi2, p, dof, exp = stats.chi2_contingency(ct, correction=False)
    small = float((exp < 5).mean())
    checks = [("ok" if n >= 20 else "warn", f"{n} observations.")]
    use_fisher = False
    if exp.min() < 1 or small > .2:
        if ct.shape == (2, 2):
            use_fisher = True
            checks.append(("warn", "Effectifs théoriques trop faibles (règle de Cochran non respectée) : test exact de Fisher utilisé."))
        else:
            checks.append(("fail" if exp.min() < 1 else "warn",
                           f"{small:.0%} des effectifs théoriques sont &lt; 5 (minimum {exp.min():.2f}) : khi-deux peu fiable. "
                           "Regroupez des modalités."))
    else:
        checks.append(("ok", "Règle de Cochran respectée (au moins 80 % des effectifs théoriques ≥ 5, aucun &lt; 1)."))
    conditions(checks)
    if use_fisher:
        _, p = stats.fisher_exact(ct.values)
    cv = np.sqrt(chi2 / (n * min(ct.shape[0] - 1, ct.shape[1] - 1)))
    vboxes([(fmt(chi2, 2), "Khi-deux", "fa-square-root-variable", "blue"), (dof, "Degrés de liberté", "fa-sitemap", "green"),
            (pfmt(p), "p-value (Fisher)" if use_fisher else "p-value", "fa-flask", "purple"),
            (f"{cv:.3f}", "V de Cramér", "fa-ruler", "orange")])
    c1, c2 = st.columns(2)
    with c1:
        section("Effectifs observés", "fa-table")
        show_df(ct)
    with c2:
        section("Profils-lignes (%)", "fa-percent")
        show_df((100 * ct.div(ct.sum(axis=1), axis=0)).round(1))
    show_fig(px.histogram(t, x=a, color=b, barmode="relative", barnorm="percent", title=f"{b} selon {a} (%)"))
    s_v = "négligeable" if cv < .1 else "faible" if cv < .3 else "modérée" if cv < .5 else "forte"
    interp("Interprétation du test d'indépendance",
           f"{'Test exact de Fisher' if use_fisher else f'Khi-deux = {chi2:.2f} avec {dof} ddl'} : p = {pfmt(p)}. "
           + ("<b>On rejette l'indépendance</b> : les deux variables sont liées." if p < .05 else "<b>On ne rejette pas l'indépendance</b> au seuil de 5 %."),
           f"Intensité de la liaison (V de Cramér = {cv:.3f}) : <b>{s_v}</b>. Un grand échantillon rend significatives des liaisons très faibles : "
           "regardez la force, pas seulement la p-value.")


def liaison_nc(d, num, cat):
    t = d.df[[num, cat]].dropna()
    groups = {k: g[num].values for k, g in t.groupby(cat) if len(g) >= 2}
    dropped = t[cat].nunique() - len(groups)
    checks = []
    if len(groups) < 2:
        conditions([("fail", "Il faut au moins 2 groupes comptant chacun 2 observations ou plus.")])
        return
    if dropped:
        checks.append(("warn", f"{dropped} groupe(s) à une seule observation écarté(s)."))
    k = len(groups)
    arrays = list(groups.values())
    n = sum(len(a) for a in arrays)
    sizes = ", ".join(f"{g} : {len(a)}" for g, a in groups.items())
    checks.append(("info", f"{k} groupes (effectifs — {sizes})."))
    pn = {g: shapiro_p(a) for g, a in groups.items()}
    normal = all((len(a) >= 30) or (not np.isnan(pn[g]) and pn[g] >= .05) for g, a in groups.items())
    if normal:
        checks.append(("ok", "Normalité acceptable dans chaque groupe (Shapiro-Wilk, ou effectif ≥ 30)."))
    else:
        bad = [g for g, a in groups.items() if len(a) < 30 and (np.isnan(pn[g]) or pn[g] < .05)]
        checks.append(("warn", f"Normalité douteuse dans : {', '.join(map(str, bad))} : test non paramétrique retenu."))
    lev = stats.levene(*arrays, center="median").pvalue if all(np.ptp(a) > 0 for a in arrays) else np.nan
    homo = (not np.isnan(lev)) and lev >= .05
    checks.append(("ok" if homo else "warn", f"Homogénéité des variances (Levene) : p = {pfmt(lev) if not np.isnan(lev) else 'n.d.'}."))
    conditions(checks)
    if k == 2:
        a, b = arrays
        if normal:
            tt = stats.ttest_ind(a, b, equal_var=False)
            sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            eff = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
            test, stat, p, effname, effv = "t de Student-Welch", tt.statistic, tt.pvalue, "d de Cohen", eff
            a_ef = abs(eff)
            eff_txt = "négligeable" if a_ef < .2 else "petit" if a_ef < .5 else "moyen" if a_ef < .8 else "grand"
        else:
            u = stats.mannwhitneyu(a, b, alternative="two-sided")
            eff = 1 - 2 * u.statistic / (len(a) * len(b))
            test, stat, p, effname, effv = "de Mann-Whitney", u.statistic, u.pvalue, "corrélation bisériale par rangs", eff
            a_ef = abs(eff)
            eff_txt = "négligeable" if a_ef < .1 else "faible" if a_ef < .3 else "moyen" if a_ef < .5 else "grand"
    else:
        if normal and homo:
            f = stats.f_oneway(*arrays)
            gm = np.concatenate(arrays).mean()
            ssb = sum(len(x) * (x.mean() - gm) ** 2 for x in arrays)
            sst = sum(((x - gm) ** 2).sum() for x in arrays)
            test, stat, p, effname, effv = "ANOVA à un facteur", f.statistic, f.pvalue, "η²", ssb / sst
        elif normal:
            from statsmodels.stats.oneway import anova_oneway
            f = anova_oneway(arrays, use_var="unequal")
            test, stat, p, effname, effv = "ANOVA de Welch", float(f.statistic), float(f.pvalue), "(non calculé)", np.nan
        else:
            h = stats.kruskal(*arrays)
            test, stat, p, effname, effv = "de Kruskal-Wallis", h.statistic, h.pvalue, "ε²", h.statistic * (n + 1) / (n ** 2 - 1)
        a_ef = effv if not np.isnan(effv) else 0
        eff_txt = "négligeable" if a_ef < .01 else "petit" if a_ef < .06 else "moyen" if a_ef < .14 else "grand"
    vboxes([(test.split(" (")[0].replace("à un facteur", "").strip(), "Test retenu", "fa-vial", "blue"),
            (fmt(stat, 3), "Statistique", "fa-calculator", "green"), (pfmt(p), "p-value", "fa-flask", "purple"),
            (fmt(effv, 3), f"Taille d'effet ({effname})", "fa-ruler", "orange")])
    show_fig(px.box(t, x=cat, y=num, color=cat, points="all", title=f"{num} selon {cat}"))
    gm = t.groupby(cat)[num].agg(["count", "mean", "median", "std"]).round(3)
    show_df(gm.rename(columns={"count": "n", "mean": "Moyenne", "median": "Médiane", "std": "Écart-type"}))
    interp(f"Interprétation du test {test}",
           f"Statistique = {fmt(stat, 3)}, p = {pfmt(p)} : "
           + ("<b>les groupes diffèrent significativement</b> au seuil de 5 %." if p < .05 else "<b>aucune différence démontrée</b> entre les groupes au seuil de 5 %."),
           f"Taille d'effet ({effname}) = {fmt(effv, 3)} : effet <b>{eff_txt}</b>.")
    if k >= 3 and normal and homo and p < .05:
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
        with st.expander("Comparaisons multiples (Tukey HSD)"):
            tk = pairwise_tukeyhsd(t[num], t[cat])
            show_df(pd.DataFrame(tk._results_table.data[1:], columns=tk._results_table.data[0]), hide_index=True)
    if k >= 3 and not normal and p < .05:
        callout("info", "Test de Kruskal-Wallis significatif : pour identifier les groupes différents, effectuez des "
                        "comparaisons deux à deux (Mann-Whitney) avec correction de Bonferroni.")


def page_liaisons():
    d = get_ctx()
    page_title("Liaisons", "Le test est choisi selon les types des deux variables", "fa-link")
    pool = d.num + d.cat
    need(len(pool) >= 2, "Il faut au moins deux variables analysables (quantitatives ou qualitatives).")
    if d.ids:
        st.caption("Identifiants exclus : " + ", ".join(d.ids))
    c1, c2 = st.columns(2)
    x = c1.selectbox("Variable 1 :", pool, format_func=lambda c: f"{c}  ({d.roles[c].lower()})")
    y = c2.selectbox("Variable 2 :", [c for c in pool if c != x], format_func=lambda c: f"{c}  ({d.roles[c].lower()})")
    if x in d.num and y in d.num:
        callout("info", "Deux quantitatives : corrélation de Pearson et de Spearman.")
        liaison_nn(d, x, y)
    elif x in d.cat and y in d.cat:
        callout("info", "Deux qualitatives : test d'indépendance du khi-deux (ou test exact de Fisher).")
        liaison_cc(d, x, y)
    else:
        num, cat = (x, y) if x in d.num else (y, x)
        callout("info", "Une quantitative et une qualitative : comparaison des groupes (t de Welch, Mann-Whitney, ANOVA, Kruskal-Wallis).")
        if d.df[cat].nunique() > 15:
            callout("warn", f"« {cat} » compte {d.df[cat].nunique()} modalités : regroupez-les pour une comparaison interprétable.")
        liaison_nc(d, num, cat)


# =============================================================================
# INFÉRENCE
# =============================================================================
def page_inference():
    d = get_ctx()
    page_title("Inférence", "Intervalles de confiance et tests de conformité", "fa-scale-balanced")
    t_m, t_p = st.tabs(["Moyenne", "Proportion"])

    with t_m, guard():
        need(d.num, "Il faut au moins une variable quantitative.")
        v = st.selectbox("Variable quantitative :", d.num, key="inf_v")
        c1, c2 = st.columns(2)
        conf = c1.slider("Niveau de confiance :", .80, .99, .95, .01)
        alpha = c2.selectbox("Seuil de risque du test :", [.10, .05, .01], index=1)
        s = d.df[v].dropna()
        n = len(s)
        need(n >= 2, "Au moins 2 observations sont nécessaires.")
        need(s.std() > 0, "La variable est constante : inférence impossible.")
        sp = shapiro_p(s)
        normal = n >= 30 or (not np.isnan(sp) and sp >= .05)
        checks = [("ok" if n >= 30 else "warn", f"Taille d'échantillon n = {n}" + (" (≥ 30 : théorème central limite).")
                  if n >= 30 else f"Taille d'échantillon n = {n} (&lt; 30) : la normalité de la variable est requise.")]
        if n < 30:
            checks.append(("ok" if normal else "warn", f"Shapiro-Wilk : p = {pfmt(sp) if not np.isnan(sp) else 'n.d.'}."))
        conditions(checks)
        m, sd = s.mean(), s.std()
        h = sd * stats.t.ppf((1 + conf) / 2, n - 1) / np.sqrt(n)
        vboxes([(fmt(m, 3), "Moyenne estimée", "fa-bullseye", "blue"), (fmt(m - h, 3), "Borne inférieure", "fa-arrow-down", "green"),
                (fmt(m + h, 3), "Borne supérieure", "fa-arrow-up", "green"), (n, "Taille n", "fa-hashtag", "purple")])
        interp("Intervalle de confiance de la moyenne",
               f"Avec une confiance de <b>{conf:.0%}</b>, la moyenne de <b>{v}</b> dans la population est comprise entre "
               f"<b>{fmt(m - h, 3)}</b> et <b>{fmt(m + h, 3)}</b> (intervalle de Student, n = {n}).")
        if not normal:
            rng = np.random.default_rng(1)
            bs = np.array([rng.choice(s.values, n).mean() for _ in range(4000)])
            lo, hi = np.quantile(bs, [(1 - conf) / 2, (1 + conf) / 2])
            callout("warn", f"Normalité non assurée : intervalle bootstrap percentile plus prudent, [{fmt(lo, 3)} ; {fmt(hi, 3)}].")
        section("Test de conformité : H0 : μ = μ0", "fa-vial")
        c1, c2 = st.columns(2)
        mu0 = c1.number_input("Valeur de référence μ0 :", value=float(round(m, 2)))
        alt = c2.selectbox("Hypothèse alternative :", ["μ ≠ μ0", "μ > μ0", "μ < μ0"])
        amap = {"μ ≠ μ0": "two-sided", "μ > μ0": "greater", "μ < μ0": "less"}[alt]
        if normal:
            r = stats.ttest_1samp(s, mu0, alternative=amap)
            name, stat, p = "t de Student", r.statistic, r.pvalue
        else:
            diff = s - mu0
            if (diff == 0).all():
                callout("fail", "Toutes les valeurs égalent μ0 : test impossible.")
                raise Halt()
            r = stats.wilcoxon(diff[diff != 0], alternative=amap)
            name, stat, p = "de Wilcoxon (normalité non assurée)", r.statistic, r.pvalue
        vboxes([(name.split(" (")[0], "Test", "fa-vial", "blue"), (fmt(stat, 3), "Statistique", "fa-calculator", "green"),
                (pfmt(p), "p-value", "fa-flask", "purple")])
        interp("Décision", f"p = {pfmt(p)} {'&lt;' if p < alpha else '≥'} {alpha} : "
               + (f"<b>on rejette H0</b>, la moyenne diffère de {mu0:g} dans le sens de l'alternative." if p < alpha
                  else f"<b>on ne rejette pas H0</b> : rien ne contredit μ = {mu0:g} au seuil de {alpha:.0%}."))

    with t_p, guard():
        need(d.cat, "Il faut au moins une variable qualitative.")
        v = st.selectbox("Variable qualitative :", d.cat, key="inf_pv")
        s = d.df[v].dropna()
        mods = sorted(s.unique())
        need(len(mods) >= 2, "La variable n'a qu'une modalité.")
        c1, c2, c3 = st.columns(3)
        mod = c1.selectbox("Modalité « succès » :", mods)
        conf = c2.slider("Niveau de confiance :", .80, .99, .95, .01, key="conf_p")
        alpha = c3.selectbox("Seuil de risque du test :", [.10, .05, .01], index=1, key="alpha_p")
        n, k = len(s), int((s == mod).sum())
        ph = k / n
        checks = [("ok" if n >= 30 else "warn", f"n = {n}" + ("" if n >= 30 else " (&lt; 30) : préférez l'intervalle exact."))]
        approx_ok = n * ph >= 5 and n * (1 - ph) >= 5
        checks.append(("ok" if approx_ok else "warn", f"n·p̂ = {n * ph:.1f} et n·(1 − p̂) = {n * (1 - ph):.1f} "
                       + ("(≥ 5 : approximation normale acceptable)." if approx_ok else "(&lt; 5) : approximation normale à éviter, utilisez Wilson ou l'intervalle exact.")))
        conditions(checks)
        bt = stats.binomtest(k, n)
        wil = bt.proportion_ci(confidence_level=conf, method="wilson")
        ex = bt.proportion_ci(confidence_level=conf, method="exact")
        vboxes([(f"{ph:.1%}", "Proportion observée", "fa-percent", "blue"), (f"[{wil.low:.1%} ; {wil.high:.1%}]", "IC de Wilson", "fa-arrows-left-right", "green"),
                (f"[{ex.low:.1%} ; {ex.high:.1%}]", "IC exact (Clopper-Pearson)", "fa-arrows-left-right", "teal"), (f"{k} / {n}", "Succès / effectif", "fa-hashtag", "purple")])
        section("Test de conformité : H0 : p = p0", "fa-vial")
        c1, c2 = st.columns(2)
        p0 = c1.number_input("Proportion de référence p0 :", 0.001, 0.999, 0.5, 0.01)
        alt = c2.selectbox("Hypothèse alternative :", ["p ≠ p0", "p > p0", "p < p0"])
        amap = {"p ≠ p0": "two-sided", "p > p0": "greater", "p < p0": "less"}[alt]
        pv = stats.binomtest(k, n, p0, alternative=amap).pvalue
        interp("Décision (test binomial exact)",
               f"p = {pfmt(pv)} {'&lt;' if pv < alpha else '≥'} {alpha} : "
               + ("<b>on rejette H0</b>." if pv < alpha else "<b>on ne rejette pas H0</b>."),
               f"La proportion de « {mod} » est estimée à <b>{ph:.1%}</b>, avec une confiance de {conf:.0%} entre {wil.low:.1%} et {wil.high:.1%}.")


# =============================================================================
# ANALYSE EN COMPOSANTES PRINCIPALES (ACP)
# =============================================================================
def kmo_bartlett(X):
    n, p = X.shape
    R = np.corrcoef(X, rowvar=False)
    det = np.linalg.det(R)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(det) if det > 0 else np.inf
    dfb = p * (p - 1) / 2
    pb = float(stats.chi2.sf(chi2, dfb)) if np.isfinite(chi2) else 0.0
    inv = np.linalg.pinv(R)
    dd = np.sqrt(np.outer(np.diag(inv), np.diag(inv)))
    part = -inv / dd
    np.fill_diagonal(part, 0)
    R0 = R.copy()
    np.fill_diagonal(R0, 0)
    r2, p2 = (R0 ** 2).sum(0), (part ** 2).sum(0)
    return {"R": R, "det": det, "chi2": chi2, "df": dfb, "p": pb,
            "msa": r2 / (r2 + p2), "kmo": r2.sum() / (r2.sum() + p2.sum())}


def pca_fit(A, scale=True):
    A = np.asarray(A, float)
    n, p = A.shape
    mu, sd = A.mean(0), A.std(0, ddof=0)
    Z = (A - mu) / (sd if scale else 1.0)
    vals, vecs = np.linalg.eigh(Z.T @ Z / n)
    o = np.argsort(vals)[::-1]
    vals, vecs = np.clip(vals[o], 0, None), vecs[:, o]
    for k in range(p):                       # convention de signe stable
        if vecs[:, k].sum() < 0:
            vecs[:, k] *= -1
    scores = Z @ vecs
    sdz = np.ones(p) if scale else sd
    corr = vecs * np.sqrt(vals) / sdz[:, None]
    with np.errstate(all="ignore"):
        ctr_ind = 100 * scores ** 2 / (n * vals)
        cos_ind = scores ** 2 / (Z ** 2).sum(1)[:, None]
    return {"vals": vals, "vecs": vecs, "scores": scores, "corr": corr, "cos_var": corr ** 2,
            "ctr_var": 100 * vecs ** 2, "ctr_ind": ctr_ind, "cos_ind": cos_ind, "Z": Z, "n": n, "p": p}


def page_acp():
    d = get_ctx()
    page_title("ACP", "Analyse en composantes principales (variables quantitatives)", "fa-diagram-project")
    need(len(d.num) >= 3, "L'ACP exige au moins <b>3 variables quantitatives</b> (identifiants et variables qualitatives exclus). "
                          "Vérifiez les rôles dans Données › Types de variables.")
    sel = st.multiselect("Variables actives :", d.num, default=d.num[:12])
    c1, c2 = st.columns(2)
    scale = c1.checkbox("ACP normée (variables centrées-réduites)", value=True)
    sup = c2.selectbox("Variable qualitative illustrative (couleur des individus) :", ["(aucune)"] + d.cat)
    need(len(sel) >= 3, "Sélectionnez au moins 3 variables actives.")
    data = d.df[sel].dropna()
    n, p = data.shape
    dropped = len(d.df) - n
    sds = data.std()
    checks = []
    if dropped:
        checks.append(("warn", f"{dropped} ligne(s) avec valeur manquante exclue(s) (suppression par ligne) ; {n} individus conservés."))
    if n <= p:
        checks.append(("fail", f"Il faut plus d'individus ({n}) que de variables ({p})."))
    elif n < 5 * p:
        checks.append(("warn", f"{n} individus pour {p} variables (moins de 5 par variable) : résultats fragiles."))
    else:
        checks.append(("ok", f"{n} individus pour {p} variables."))
    if (sds == 0).any():
        checks.append(("fail", "Variable(s) constante(s) : " + ", ".join(sds[sds == 0].index) + "."))
    if not scale and sds.max() / max(sds[sds > 0].min(), 1e-12) > 5:
        checks.append(("warn", "Échelles très différentes et ACP non normée : les variables à grande variance domineront. Cochez l'ACP normée."))
    if not any(s == "fail" for s, _ in checks):
        kb = kmo_bartlett(data.values)
        if kb["p"] < .05:
            checks.append(("ok", f"Test de sphéricité de Bartlett significatif (p = {pfmt(kb['p'])}) : les variables sont corrélées, l'ACP a un sens."))
        else:
            checks.append(("warn", f"Bartlett non significatif (p = {pfmt(kb['p'])}) : variables peut-être indépendantes, l'ACP est peu pertinente."))
        k_ = kb["kmo"]
        lab = "excellent" if k_ >= .9 else "bon" if k_ >= .8 else "moyen" if k_ >= .7 else "médiocre" if k_ >= .6 else "mauvais" if k_ >= .5 else "inacceptable"
        checks.append(("ok" if k_ >= .6 else "warn", f"Indice KMO = {k_:.3f} ({lab}). Un KMO &lt; 0,5 déconseille l'analyse."))
        if kb["det"] < 1e-8:
            checks.append(("warn", "Déterminant de la matrice de corrélation quasi nul : colinéarité quasi parfaite entre variables."))
    if not conditions(checks):
        raise Halt()
    r = pca_fit(data.values, scale)
    vals = r["vals"]
    inert = 100 * vals / vals.sum()
    kaiser = int((vals > (1 if scale else vals.mean())).sum())
    k80 = int(np.searchsorted(np.cumsum(inert), 80) + 1)
    vboxes([(n, "Individus", "fa-users", "blue"), (p, "Variables", "fa-columns", "green"),
            (kaiser, "Axes (critère de Kaiser)", "fa-filter", "purple"), (f"{inert[:2].sum():.1f} %", "Inertie du plan 1-2", "fa-chart-pie", "orange")])

    t_diag, t_val, t_var, t_ind, t_exp = st.tabs(["Corrélations & KMO", "Valeurs propres", "Variables", "Individus", "Exporter"])
    names = [f"Dim {i + 1}" for i in range(p)]
    with t_diag, guard():
        show_fig(px.imshow(pd.DataFrame(kb["R"], index=sel, columns=sel), text_auto=".2f", zmin=-1, zmax=1,
                           color_continuous_scale="RdBu_r", title="Matrice de corrélation"))
        show_df(pd.DataFrame({"Variable": sel, "MSA (adéquation individuelle)": kb["msa"].round(3)}), hide_index=True)
    with t_val, guard():
        tab = pd.DataFrame({"Axe": names, "Valeur propre": vals.round(4), "% d'inertie": inert.round(2),
                            "% cumulé": np.cumsum(inert).round(2)})
        c1, c2 = st.columns([1, 2])
        with c1:
            show_df(tab, hide_index=True)
        with c2:
            fig = go.Figure()
            fig.add_bar(x=names, y=vals, name="Valeur propre", marker_color=BLUE)
            fig.add_scatter(x=names, y=np.cumsum(inert), name="% cumulé", yaxis="y2", mode="lines+markers", line=dict(color=RED))
            fig.add_hline(y=1 if scale else vals.mean(), line_dash="dash", line_color=GREEN,
                          annotation_text="seuil de Kaiser")
            fig.update_layout(title="Éboulis des valeurs propres", yaxis_title="Valeur propre",
                              yaxis2=dict(overlaying="y", side="right", title="% cumulé", range=[0, 105]))
            show_fig(fig)
        interp("Combien d'axes retenir ?",
               f"Critère de Kaiser : <b>{kaiser}</b> axe(s) ; 80 % de l'inertie atteints avec <b>{k80}</b> axe(s) ; "
               "cherchez aussi le coude de l'éboulis. L'inertie totale vaut " + (f"{p} (nombre de variables)." if scale else f"{vals.sum():.2f}."))
    with t_var, guard():
        k = max(2, min(p, 8))
        c1, c2 = st.columns(2)
        ax1 = c1.selectbox("Axe horizontal :", names[:k], 0)
        ax2 = c2.selectbox("Axe vertical :", names[:k], 1)
        i, j = names.index(ax1), names.index(ax2)
        if i == j:
            callout("warn", "Choisissez deux axes différents.")
        else:
            fig = go.Figure()
            th = np.linspace(0, 2 * np.pi, 200)
            fig.add_scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#94a3b8"), showlegend=False)
            for q, v in enumerate(sel):
                fig.add_scatter(x=[0, r["corr"][q, i]], y=[0, r["corr"][q, j]], mode="lines+markers+text",
                                text=["", v], textposition="top center", line=dict(color=BLUE), showlegend=False,
                                marker=dict(size=[0, 7]))
            fig.update_layout(title=f"Cercle des corrélations ({ax1} : {inert[i]:.1f} %, {ax2} : {inert[j]:.1f} %)",
                              xaxis=dict(range=[-1.15, 1.15], title=ax1), yaxis=dict(range=[-1.15, 1.15], title=ax2, scaleanchor="x"),
                              height=620)
            show_fig(fig)
        kk = min(p, 5)
        t1 = pd.DataFrame(r["corr"][:, :kk], index=sel, columns=[f"Corr. {x}" for x in names[:kk]]).round(3)
        t2 = pd.DataFrame(r["ctr_var"][:, :kk], index=sel, columns=[f"Contr. {x} (%)" for x in names[:kk]]).round(2)
        t3 = pd.DataFrame(r["cos_var"][:, :kk], index=sel, columns=[f"cos² {x}" for x in names[:kk]]).round(3)
        show_df(pd.concat([t1, t2, t3], axis=1))
        lines = []
        for a in range(min(2, p)):
            top = np.argsort(-np.abs(r["corr"][:, a]))[:3]
            lines.append(f"<b>{names[a]}</b> ({inert[a]:.1f} %) est surtout portée par "
                         + ", ".join(f"{sel[q]} ({r['corr'][q, a]:+.2f})" for q in top) + ".")
        interp("Lecture du cercle", *lines, "Deux variables proches et loin du centre sont corrélées positivement ; "
                                            "opposées, négativement ; orthogonales, indépendantes. Seules les variables proches du cercle sont bien représentées.")
    with t_ind, guard():
        c1, c2 = st.columns(2)
        a1 = c1.selectbox("Axe horizontal :", names[:max(2, min(p, 8))], 0, key="ia1")
        a2 = c2.selectbox("Axe vertical :", names[:max(2, min(p, 8))], 1, key="ia2")
        i, j = names.index(a1), names.index(a2)
        if i != j:
            plot = pd.DataFrame({a1: r["scores"][:, i], a2: r["scores"][:, j]}, index=data.index)
            if sup != "(aucune)":
                plot[sup] = d.df.loc[data.index, sup].fillna("(manquant)").values
            if len(plot) > 3000:
                plot = plot.sample(3000, random_state=0)
                callout("info", "Affichage limité à 3000 individus tirés au hasard.")
            show_fig(px.scatter(plot, x=a1, y=a2, color=None if sup == "(aucune)" else sup,
                                title=f"Plan des individus ({a1} : {inert[i]:.1f} %, {a2} : {inert[j]:.1f} %)").update_yaxes(scaleanchor="x"))
        kk = min(p, 3)
        ti = pd.DataFrame({"Individu": data.index})
        for a in range(kk):
            ti[f"Coord. {names[a]}"] = r["scores"][:, a].round(3)
            ti[f"Contr. {names[a]} (%)"] = r["ctr_ind"][:, a].round(2)
        ti["cos² plan 1-2"] = (r["cos_ind"][:, 0] + r["cos_ind"][:, 1]).round(3)
        show_df(ti.sort_values("Contr. Dim 1 (%)", ascending=False).head(50), hide_index=True)
        st.caption("Les 50 individus contribuant le plus à l'axe 1 sont affichés.")
    with t_exp, guard():
        kx = st.number_input("Nombre de composantes à ajouter à la base :", 1, p, min(max(kaiser, 2), p))
        callout("info", "Les coordonnées (CP1, CP2…) deviennent des variables quantitatives utilisables en classification (CAH) ou en régression. "
                        "Les lignes exclues de l'ACP reçoivent une valeur manquante.")
        if btn("Ajouter les composantes à la base", ":material/add_circle:"):
            new = d.raw.copy()
            clash = [f"CP{a + 1}" for a in range(int(kx)) if f"CP{a + 1}" in new.columns]
            if clash:
                callout("fail", "Colonnes déjà présentes : " + ", ".join(clash))
            else:
                for a in range(int(kx)):
                    col = pd.Series(np.nan, index=d.raw.index)
                    col.loc[data.index] = r["scores"][:, a]
                    new[f"CP{a + 1}"] = col
                commit(new, f"ACP : ajout de {int(kx)} composante(s) principale(s).")
                for a in range(int(kx)):
                    st.session_state.roles[f"CP{a + 1}"] = "Quantitative"
                notify(f"{int(kx)} composante(s) ajoutée(s) à la base.")
                st.rerun()


# =============================================================================
# ANALYSE FACTORIELLE DES CORRESPONDANCES (AFC)
# =============================================================================
def ca_fit(N):
    N = np.asarray(N, float)
    n = N.sum()
    P = N / n
    r, c = P.sum(1), P.sum(0)
    E = np.outer(r, c)
    S = (P - E) / np.sqrt(E)
    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    K = min(N.shape) - 1
    lam = sv[:K] ** 2
    F = (U[:, :K] / np.sqrt(r)[:, None]) * sv[:K]
    G = (Vt.T[:, :K] / np.sqrt(c)[:, None]) * sv[:K]
    d2r = (((P / r[:, None] - c) ** 2) / c).sum(1)
    d2c = (((P / c - r[:, None]) ** 2) / r[:, None]).sum(0)
    with np.errstate(all="ignore"):
        return {"n": n, "r": r, "c": c, "lam": lam, "F": F, "G": G, "K": K,
                "ctr_r": 100 * r[:, None] * F ** 2 / lam, "ctr_c": 100 * c[:, None] * G ** 2 / lam,
                "cos_r": F ** 2 / d2r[:, None], "cos_c": G ** 2 / d2c[:, None]}


def page_afc():
    d = get_ctx()
    page_title("AFC", "Analyse factorielle des correspondances (tableau de contingence)", "fa-table-cells")
    mode = st.radio("Source du tableau de contingence :",
                    ["Croiser deux variables qualitatives de la base", "Tableau déjà construit (lignes = modalités, colonnes = effectifs)"])
    if mode.startswith("Croiser"):
        need(len(d.cat) >= 2, "L'AFC exige au moins <b>2 variables qualitatives</b> (ou un tableau de contingence déjà construit).")
        c1, c2 = st.columns(2)
        a = c1.selectbox("Variable en lignes :", d.cat)
        b = c2.selectbox("Variable en colonnes :", [c for c in d.cat if c != a])
        t = d.df[[a, b]].dropna()
        tab = pd.crosstab(t[a], t[b])
        rl, cl = a, b
    else:
        need(d.all and d.num, "Il faut une colonne de libellés et des colonnes numériques d'effectifs.")
        lab = st.selectbox("Colonne des libellés (modalités en lignes) :", d.all)
        cols = st.multiselect("Colonnes d'effectifs :", [c for c in d.num if c != lab], default=[c for c in d.num if c != lab])
        need(len(cols) >= 2, "Sélectionnez au moins 2 colonnes d'effectifs.")
        tab = d.raw.set_index(lab)[cols].apply(pd.to_numeric, errors="coerce")
        rl, cl = lab, "colonnes"
    checks = []
    if tab.isna().any().any():
        checks.append(("fail", "Le tableau contient des valeurs manquantes ou non numériques."))
    elif (tab.values < 0).any():
        checks.append(("fail", "Un tableau de contingence ne peut pas contenir d'effectif négatif."))
    else:
        empty_r, empty_c = (tab.sum(1) == 0).sum(), (tab.sum(0) == 0).sum()
        if empty_r or empty_c:
            tab = tab.loc[tab.sum(1) > 0, tab.sum(0) > 0]
            checks.append(("warn", f"{empty_r} ligne(s) et {empty_c} colonne(s) vides retirées."))
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            checks.append(("fail", "Il faut au moins 2 lignes et 2 colonnes non vides."))
        else:
            if not np.allclose(tab.values, np.round(tab.values)):
                checks.append(("warn", "Les valeurs ne sont pas des effectifs entiers : le test du khi-deux perd son sens."))
            n = tab.values.sum()
            chi2, p, dof, exp = stats.chi2_contingency(tab.values, correction=False)
            if p < .05:
                checks.append(("ok", f"Khi-deux d'indépendance significatif (p = {pfmt(p)}) : il existe une liaison à analyser."))
            else:
                checks.append(("warn", f"Khi-deux non significatif (p = {pfmt(p)}) : lignes et colonnes semblent indépendantes, l'AFC ne révélera rien d'interprétable."))
            small = (exp < 5).mean()
            checks.append(("ok" if small <= .2 else "warn", f"{small:.0%} d'effectifs théoriques &lt; 5" + ("." if small <= .2 else " : regroupez des modalités rares (elles peuvent dominer les axes).")))
            K = min(tab.shape) - 1
            checks.append(("ok" if K >= 2 else "warn", f"Nombre d'axes factoriels : min(lignes, colonnes) − 1 = {K}" + ("." if K >= 2 else " : un seul axe, pas de plan factoriel.")))
    if not conditions(checks):
        raise Halt()
    ca = ca_fit(tab.values)
    K = ca["K"]
    inertia = ca["lam"].sum()
    vboxes([(int(n), "Effectif total", "fa-hashtag", "blue"), (f"{tab.shape[0]} × {tab.shape[1]}", "Dimensions", "fa-table-cells", "green"),
            (fmt(inertia, 4), "Inertie totale (φ² = χ²/n)", "fa-atom", "purple"),
            (f"{np.sqrt(chi2 / (n * K)):.3f}", "V de Cramér", "fa-ruler", "orange")])
    t_tab, t_val, t_plan, t_ctr = st.tabs(["Tableau & profils", "Valeurs propres", "Plan factoriel", "Contributions & cos²"])
    with t_tab, guard():
        c1, c2 = st.columns(2)
        with c1:
            section("Effectifs observés", "fa-table")
            show_df(tab)
            section("Profils-lignes (%)", "fa-percent")
            show_df((100 * tab.div(tab.sum(1), axis=0)).round(1))
        with c2:
            section("Effectifs théoriques", "fa-calculator")
            show_df(pd.DataFrame(exp, index=tab.index, columns=tab.columns).round(2))
            section("Profils-colonnes (%)", "fa-percent")
            show_df((100 * tab.div(tab.sum(0), axis=1)).round(1))
        st.caption(f"χ² = {chi2:.3f}, ddl = {dof}, p = {pfmt(p)}.")
    names = [f"Dim {i + 1}" for i in range(K)]
    pct = 100 * ca["lam"] / inertia
    with t_val, guard():
        tv = pd.DataFrame({"Axe": names, "Valeur propre": ca["lam"].round(5), "% d'inertie": pct.round(2), "% cumulé": np.cumsum(pct).round(2)})
        c1, c2 = st.columns([1, 2])
        with c1:
            show_df(tv, hide_index=True)
        with c2:
            fig = px.bar(tv, x="Axe", y="% d'inertie", title="Éboulis des valeurs propres")
            show_fig(fig)
        interp("Inertie", f"L'inertie totale ({inertia:.4f}) est égale à χ²/n : elle mesure l'écart global à l'indépendance. "
                          f"Le premier axe en restitue <b>{pct[0]:.1f} %</b>" + (f", les deux premiers <b>{pct[:2].sum():.1f} %</b>." if K >= 2 else "."))
    with t_plan, guard():
        if K < 2:
            callout("warn", "Un seul axe factoriel : représentation sur une droite.")
            show_df(pd.DataFrame({"Modalité": list(tab.index) + list(tab.columns), "Coord. Dim 1": np.r_[ca["F"][:, 0], ca["G"][:, 0]].round(4)}), hide_index=True)
        else:
            c1, c2 = st.columns(2)
            a1 = c1.selectbox("Axe horizontal :", names, 0)
            a2 = c2.selectbox("Axe vertical :", names, 1)
            i, j = names.index(a1), names.index(a2)
            if i != j:
                fig = go.Figure()
                fig.add_scatter(x=ca["F"][:, i], y=ca["F"][:, j], mode="markers+text", text=[str(x) for x in tab.index],
                                textposition="top center", name=f"Lignes ({rl})", marker=dict(color=BLUE, size=10))
                fig.add_scatter(x=ca["G"][:, i], y=ca["G"][:, j], mode="markers+text", text=[str(x) for x in tab.columns],
                                textposition="top center", name=f"Colonnes ({cl})", marker=dict(color=RED, size=10, symbol="diamond"))
                fig.add_hline(y=0, line_color="#94a3b8")
                fig.add_vline(x=0, line_color="#94a3b8")
                fig.update_layout(title=f"Plan factoriel ({a1} : {pct[i]:.1f} %, {a2} : {pct[j]:.1f} %)", xaxis_title=a1, yaxis_title=a2, height=620)
                show_fig(fig)
                interp("Lecture", "Deux modalités d'une même variable proches ont des profils semblables. Une ligne et une colonne proches "
                                  "s'attirent (attraction) ; éloignées, elles se repoussent. N'interprétez que les modalités à forte contribution et bon cos².")
    with t_ctr, guard():
        kk = min(K, 3)
        def block(lbl, idx, F, ctr, cos):
            df_ = pd.DataFrame(index=idx)
            for a in range(kk):
                df_[f"Coord. {names[a]}"] = F[:, a].round(4)
                df_[f"Contr. {names[a]} (%)"] = ctr[:, a].round(2)
                df_[f"cos² {names[a]}"] = cos[:, a].round(3)
            section(lbl, "fa-list")
            show_df(df_)
        block(f"Lignes ({rl})", tab.index, ca["F"], ca["ctr_r"], ca["cos_r"])
        block(f"Colonnes ({cl})", tab.columns, ca["G"], ca["ctr_c"], ca["cos_c"])
        callout("info", "Une modalité est dite contributive sur un axe si sa contribution dépasse la contribution moyenne (100 / nombre de modalités).")


# =============================================================================
# CLASSIFICATION AUTOMATIQUE (CAH + k-means)
# =============================================================================
def cluster_prep(d, key):
    need(len(d.num) >= 2, "La classification exige au moins <b>2 variables quantitatives</b> (distances euclidiennes). "
                          "Les variables qualitatives et identifiants sont exclus ; passez par l'AFC/ACM ou recodez-les.")
    sel = st.multiselect("Variables de classification :", d.num, default=d.num[:10], key=f"cl_sel_{key}")
    std = st.checkbox("Centrer-réduire les variables (recommandé)", value=True, key=f"cl_std_{key}")
    need(len(sel) >= 2, "Sélectionnez au moins 2 variables.")
    data = d.df[sel].dropna()
    checks = []
    if len(d.df) - len(data):
        checks.append(("warn", f"{len(d.df) - len(data)} ligne(s) incomplète(s) exclue(s) ; {len(data)} individus classés."))
    if len(data) < 10:
        checks.append(("fail", "Moins de 10 individus complets : classification non pertinente."))
    z0 = data.std()
    if (z0 == 0).any():
        checks.append(("fail", "Variable(s) constante(s) : " + ", ".join(z0[z0 == 0].index) + "."))
    if not std and z0.max() / max(z0[z0 > 0].min(), 1e-12) > 5:
        checks.append(("warn", "Échelles très différentes sans standardisation : les grandes échelles dominent les distances."))
    if std:
        checks.append(("ok", "Variables standardisées : chaque variable pèse autant dans la distance."))
    if checks and not conditions(checks):
        raise Halt()
    Z = StandardScaler().fit_transform(data.values) if std else data.values
    return sel, data, Z


def show_clusters(d, sel, data, Z, labels, tag):
    k = len(np.unique(labels))
    lab = pd.Series(labels, index=data.index, name=tag)
    sizes = lab.value_counts().sort_index()
    tss = ((Z - Z.mean(0)) ** 2).sum()
    wss = sum(((Z[labels == g] - Z[labels == g].mean(0)) ** 2).sum() for g in np.unique(labels))
    r2 = 1 - wss / tss
    vboxes([(k, "Classes", "fa-sitemap", "blue"), (f"{100 * r2:.1f} %", "Inertie inter-classes (R²)", "fa-percent", "green"),
            (int(sizes.min()), "Plus petite classe", "fa-arrow-down", "orange"), (int(sizes.max()), "Plus grande classe", "fa-arrow-up", "purple")])
    prof = data.assign(Classe=labels).groupby("Classe").mean()
    prof.loc["Ensemble"] = data.mean()
    prof.insert(0, "Effectif", list(sizes.values) + [len(data)])
    prof.index = prof.index.astype(str)
    section("Profil moyen de chaque classe", "fa-table")
    show_df(prof.round(3))
    pc = pca_fit(Z, scale=False)
    vis = pd.DataFrame({"Axe 1": pc["scores"][:, 0], "Axe 2": pc["scores"][:, 1], "Classe": lab.astype(str).values})
    ev = 100 * pc["vals"] / pc["vals"].sum()
    show_fig(px.scatter(vis, x="Axe 1", y="Axe 2", color="Classe", title=f"Classes projetées sur le premier plan de l'ACP ({ev[:2].sum():.1f} % d'inertie)"))
    best = (prof.drop(index="Ensemble").iloc[:, 1:] - data.mean()) / data.std()
    lines = []
    for g in best.index:
        top = best.loc[g].abs().sort_values(ascending=False).index[:2]
        lines.append(f"<b>Classe {g}</b> ({int(sizes[int(g)])} individus) : " + ", ".join(
            f"{v} {'élevé' if best.loc[g, v] > 0 else 'faible'}" for v in top) + ".")
    interp("Caractérisation des classes", *lines, f"La partition explique {100 * r2:.1f} % de l'inertie totale.")
    if btn("Ajouter la classe à la base", ":material/add_circle:", key=f"add_{tag}"):
        new = d.raw.copy()
        if tag in new.columns:
            callout("fail", f"La colonne « {tag} » existe déjà (supprimez-la ou renommez-la).")
        else:
            col = pd.Series(np.nan, index=d.raw.index, dtype=object)
            col.loc[data.index] = [f"C{g}" for g in labels]
            new[tag] = col
            commit(new, f"Ajout de la variable de classe « {tag} » ({k} classes).")
            st.session_state.roles[tag] = "Qualitative"
            notify(f"Variable « {tag} » ajoutée.")
            st.rerun()


def draw_dendrogram(Zl, n, k):
    dd = dendrogram(Zl, truncate_mode="lastp", p=min(30, n), no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(dd["icoord"], dd["dcoord"]):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=BLUE), showlegend=False, hoverinfo="skip")
    if k > 1 and k <= n:
        cut = (Zl[n - k - 1, 2] + Zl[n - k, 2]) / 2 if k < n else 0
        fig.add_hline(y=cut, line_dash="dash", line_color=RED, annotation_text=f"coupure à {k} classes")
    fig.update_layout(title="Dendrogramme (critère de Ward, 30 dernières fusions)", yaxis_title="Distance de fusion", xaxis=dict(showticklabels=False))
    return fig


def page_classification():
    d = get_ctx()
    page_title("Classification", "CAH, k-means (non supervisée) et classification supervisée", "fa-sitemap")
    t_cah, t_km, t_sup = st.tabs(["CAH (Ward)", "k-means", "Classification supervisée"])

    with t_cah, guard():
        sel, data, Z = cluster_prep(d, "cah")
        n = len(data)
        if n > 3000:
            callout("fail", f"{n} individus : la CAH exige la matrice des distances (trop lourde au-delà de 3000). "
                            "Utilisez k-means ou extrayez un échantillon (module Sondages).")
        else:
            Zl = linkage(Z, method="ward")
            hs = Zl[:, 2]
            lo = max(0, n - 11)
            gaps = np.diff(hs)[lo:n - 2]
            kbest = int(n - (lo + int(np.argmax(gaps)) + 1)) if len(gaps) else 3
            kbest = int(np.clip(kbest, 2, 10))
            k = st.slider("Nombre de classes :", 2, min(10, n - 1), min(kbest, n - 1), key="k_cah")
            show_fig(draw_dendrogram(Zl, n, k))
            h = hs[::-1][:15]
            show_fig(px.bar(x=list(range(1, len(h) + 1)), y=h, labels={"x": "Rang de la fusion (en partant de la dernière)", "y": "Indice de niveau"},
                            title="Indices de niveau : un saut marqué suggère le nombre de classes"))
            callout("info", f"Le plus grand saut d'indice parmi les dernières fusions suggère <b>{kbest}</b> classes.")
            labels = fcluster(Zl, k, "maxclust")
            show_clusters(d, sel, data, Z, labels, "Classe_CAH")

    with t_km, guard():
        sel, data, Z = cluster_prep(d, "km")
        n = len(data)
        kmax = min(10, n - 1)
        ks = list(range(2, kmax + 1))
        inert, sil = [], []
        rng = np.random.default_rng(0)
        idx = rng.choice(n, min(n, 2000), replace=False)
        for kk in ks:
            m = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(Z)
            inert.append(m.inertia_)
            sil.append(silhouette_score(Z[idx], m.labels_[idx]))
        c1, c2 = st.columns(2)
        with c1:
            show_fig(px.line(x=ks, y=inert, markers=True, labels={"x": "k", "y": "Inertie intra-classe"}, title="Méthode du coude"))
        with c2:
            show_fig(px.line(x=ks, y=sil, markers=True, labels={"x": "k", "y": "Silhouette moyenne"}, title="Indice de silhouette (à maximiser)"))
        k_sil = ks[int(np.argmax(sil))]
        callout("info", f"La silhouette est maximale pour <b>k = {k_sil}</b> ({max(sil):.3f}). "
                        "Au-dessus de 0,5 la structure est nette, sous 0,25 elle est faible.")
        k = st.slider("Nombre de classes :", 2, kmax, k_sil, key="k_km")
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        show_clusters(d, sel, data, Z, m.labels_ + 1, "Classe_KMeans")

    with t_sup, guard():
        supervised_classification(d)


# =============================================================================
# CLASSIFICATION SUPERVISÉE
# =============================================================================
def supervised_classification(d):
    need(d.cat, "La classification supervisée exige une variable cible <b>qualitative</b>. "
                "Pour prédire une variable quantitative, utilisez le module Régression.")
    y_name = st.selectbox("Variable à prédire (qualitative) :", d.cat, key="sup_y")
    pool = [c for c in d.num + d.cat if c != y_name]
    need(pool, "Aucune variable explicative disponible.")
    xs = st.multiselect("Variables explicatives :", pool, default=[c for c in d.num if c != y_name][:8] or pool[:3], key="sup_x")
    need(xs, "Sélectionnez au moins une variable explicative.")
    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("Modèle :", ["Régression logistique", "Arbre de décision", "Forêt aléatoire", "k plus proches voisins"])
    test_size = c2.slider("Part de test :", .1, .4, .25, .05)
    extra = c3.slider("k voisins" if model_name.startswith("k") else "Profondeur max.", 1, 25 if model_name.startswith("k") else 12,
                      7 if model_name.startswith("k") else 4) if model_name in ("k plus proches voisins", "Arbre de décision") else None
    data = d.df[[y_name] + xs].dropna()
    vc = data[y_name].value_counts()
    checks = []
    if len(d.df) - len(data):
        checks.append(("warn", f"{len(d.df) - len(data)} ligne(s) incomplète(s) exclue(s)."))
    if len(vc) < 2:
        checks.append(("fail", "La cible n'a qu'une classe."))
    elif vc.min() < 5:
        checks.append(("fail", f"La classe « {vc.idxmin()} » compte {vc.min()} observation(s) (minimum 5 requis pour apprendre et évaluer)."))
    else:
        checks.append(("ok", f"{len(vc)} classes, effectif minimal {vc.min()}."))
    if len(data) < 30:
        checks.append(("fail", "Moins de 30 observations complètes : évaluation non fiable."))
    if len(vc) >= 2 and vc.min() / vc.sum() < .1:
        checks.append(("warn", "Classes déséquilibrées (moins de 10 % pour la plus rare) : l'exactitude est trompeuse, regardez F1 et AUC."))
    if model_name == "Régression logistique" and vc.min() / max(len(xs), 1) < 10:
        checks.append(("warn", "Moins de 10 observations de la classe rare par variable explicative : risque de surapprentissage."))
    if not conditions(checks):
        raise Halt()
    X = pd.get_dummies(data[xs], columns=[c for c in xs if c in d.cat], drop_first=True, dtype=float)
    y = data[y_name]
    if not btn("Entraîner et évaluer le modèle", ":material/model_training:", key="sup_go"):
        return
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    base = {"Régression logistique": LogisticRegression(max_iter=2000),
            "Arbre de décision": DecisionTreeClassifier(max_depth=extra, random_state=42),
            "Forêt aléatoire": RandomForestClassifier(n_estimators=200, random_state=42),
            "k plus proches voisins": KNeighborsClassifier(n_neighbors=extra or 5)}[model_name]
    pipe = Pipeline([("sc", StandardScaler()), ("m", base)]) if model_name in ("Régression logistique", "k plus proches voisins") else Pipeline([("m", base)])
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    acc = accuracy_score(yte, pred)
    majority = vc.max() / vc.sum()
    f1 = f1_score(yte, pred, average="macro")
    auc = np.nan
    try:
        pr = pipe.predict_proba(Xte)
        cl = list(pipe.classes_)
        auc = roc_auc_score(yte == cl[1], pr[:, 1]) if len(cl) == 2 else roc_auc_score(yte, pr, multi_class="ovr", average="macro", labels=cl)
    except Exception:
        pass
    cv_txt = "n.d."
    if vc.min() >= 5:
        cv_txt = f"{cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean():.3f}"
    vboxes([(f"{acc:.3f}", "Exactitude (test)", "fa-bullseye", "blue"), (f"{majority:.3f}", "Référence : classe majoritaire", "fa-flag", "orange"),
            (f"{f1:.3f}", "F1 macro", "fa-scale-balanced", "green"), (fmt(auc, 3), "AUC", "fa-chart-area", "purple"),
            (cv_txt, "Exactitude (validation croisée 5 blocs)", "fa-rotate", "teal")])
    cm = pd.DataFrame(confusion_matrix(yte, pred, labels=pipe.classes_), index=[f"Réel : {c}" for c in pipe.classes_],
                      columns=[f"Prédit : {c}" for c in pipe.classes_])
    c1, c2 = st.columns(2)
    with c1:
        show_fig(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Matrice de confusion (jeu de test)"))
    with c2:
        m = pipe.named_steps["m"]
        if hasattr(m, "feature_importances_"):
            imp = pd.Series(m.feature_importances_, index=X.columns).sort_values()
            show_fig(px.bar(imp, orientation="h", title="Importance des variables", labels={"value": "Importance", "index": ""}))
        elif hasattr(m, "coef_"):
            imp = pd.Series(np.abs(m.coef_).mean(0), index=X.columns).sort_values()
            show_fig(px.bar(imp, orientation="h", title="|Coefficient| (variables standardisées)", labels={"value": "|coef|", "index": ""}))
        else:
            callout("info", "Le modèle des k plus proches voisins ne fournit pas d'importance de variables.")
    log_action(f"Classification supervisée « {model_name} » sur « {y_name} » : exactitude test = {acc:.3f}.")
    interp("Interprétation",
           f"Sur {len(yte)} observations de test, le modèle classe correctement <b>{acc:.1%}</b> des cas, contre {majority:.1%} pour une règle naïve "
           f"(toujours prédire « {vc.idxmax()} »). " + ("Le gain est réel." if acc > majority + .02 else "<b>Le modèle ne fait pas mieux que la règle naïve</b> : les variables explicatives sont peu informatives."),
           "Comparez l'exactitude de test à celle de la validation croisée : un grand écart signale du surapprentissage.")


# =============================================================================
# RÉGRESSION
# =============================================================================
def design_matrix(d, data, xs):
    return pd.get_dummies(data[xs], columns=[c for c in xs if c in d.cat], drop_first=True, dtype=float)


def vif_table(X):
    Xc = sm.add_constant(X, has_constant="add")
    rows = []
    for i, c in enumerate(Xc.columns):
        if c == "const":
            continue
        try:
            rows.append((c, variance_inflation_factor(Xc.values, i)))
        except Exception:
            rows.append((c, np.nan))
    return pd.DataFrame(rows, columns=["Variable", "VIF"])


def page_regression():
    d = get_ctx()
    page_title("Régression", "Régression linéaire multiple et régression logistique", "fa-chart-line")
    t_lin, t_log = st.tabs(["Linéaire multiple (Y quantitative)", "Logistique (Y binaire)"])

    with t_lin, guard():
        need(len(d.num) >= 2, "La régression linéaire exige une variable à expliquer <b>quantitative</b> et au moins une variable explicative.")
        y = st.selectbox("Variable à expliquer Y (quantitative) :", d.num, key="ols_y")
        pool = [c for c in d.num + d.cat if c != y]
        xs = st.multiselect("Variables explicatives X :", pool, default=[c for c in d.num if c != y][:5], key="ols_x")
        need(xs, "Sélectionnez au moins une variable explicative.")
        data = d.df[[y] + xs].dropna()
        X = design_matrix(d, data, xs)
        n, k = X.shape
        checks = []
        if len(d.df) - n:
            checks.append(("warn", f"{len(d.df) - n} ligne(s) incomplète(s) exclue(s) ; {n} observations utilisées."))
        if data[y].nunique() <= 2:
            checks.append(("fail", "Y ne prend que 2 valeurs : utilisez la régression logistique."))
        elif data[y].nunique() <= 6:
            checks.append(("warn", f"Y ne prend que {data[y].nunique()} valeurs distinctes : est-elle réellement continue ?"))
        if data[y].std() == 0:
            checks.append(("fail", "Y est constante."))
        if n <= k + 1:
            checks.append(("fail", f"{n} observations pour {k} coefficients : modèle non estimable."))
        elif n < 10 * k:
            checks.append(("warn", f"{n} observations pour {k} coefficients (règle : au moins 10 par coefficient)."))
        else:
            checks.append(("ok", f"{n} observations pour {k} coefficients (≥ 10 par coefficient)."))
        wide = [c for c in xs if c in d.cat and data[c].nunique() > 10]
        if wide:
            checks.append(("warn", "Variable(s) qualitative(s) à plus de 10 modalités : " + ", ".join(wide)))
        if not conditions(checks):
            raise Halt()
        try:
            fit = sm.OLS(data[y].values, sm.add_constant(X, has_constant="add")).fit()
        except Exception as e:
            callout("fail", f"Estimation impossible (colinéarité parfaite ?) : {e}")
            raise Halt()
        vboxes([(f"{fit.rsquared:.3f}", "R²", "fa-bullseye", "blue"), (f"{fit.rsquared_adj:.3f}", "R² ajusté", "fa-bullseye", "green"),
                (pfmt(fit.f_pvalue), "p-value du test de Fisher", "fa-flask", "purple"), (f"{np.sqrt(fit.mse_resid):.3f}", "Écart-type résiduel", "fa-ruler", "orange")])
        coefs = pd.DataFrame({"Coefficient": fit.params, "Écart-type": fit.bse, "t": fit.tvalues, "p-value": fit.pvalues,
                              "IC 95 % bas": fit.conf_int()[0], "IC 95 % haut": fit.conf_int()[1]})
        coefs.index = ["Constante"] + list(X.columns)
        coefs["Signif."] = np.where(coefs["p-value"] < .001, "***", np.where(coefs["p-value"] < .01, "**", np.where(coefs["p-value"] < .05, "*", "")))
        section("Coefficients estimés", "fa-table")
        show_df(coefs.round(4))
        resid, fitted = fit.resid, fit.fittedvalues
        section("Diagnostics du modèle", "fa-stethoscope")
        vt = vif_table(X) if k >= 2 else pd.DataFrame({"Variable": list(X.columns), "VIF": [1.0]})
        sh = shapiro_p(resid)
        bp = het_breuschpagan(resid, sm.add_constant(X, has_constant="add"))[1]
        dw = durbin_watson(resid)
        cook = fit.get_influence().cooks_distance[0]
        diag = [("ok" if vt["VIF"].max() < 5 else "warn" if vt["VIF"].max() < 10 else "fail",
                 f"Colinéarité : VIF maximal = {vt['VIF'].max():.2f} (&lt; 5 satisfaisant, &gt; 10 problématique)."),
                ("ok" if not np.isnan(sh) and sh >= .05 else "warn", f"Normalité des résidus (Shapiro-Wilk) : p = {pfmt(sh) if not np.isnan(sh) else 'n.d.'}."),
                ("ok" if bp >= .05 else "warn", f"Homoscédasticité (Breusch-Pagan) : p = {pfmt(bp)}" + ("." if bp >= .05 else " : variance des erreurs non constante, envisagez une transformation (log) ou des erreurs robustes.")),
                ("info", f"Durbin-Watson = {dw:.2f} (proche de 2 : pas d'autocorrélation ; pertinent seulement si les lignes sont ordonnées dans le temps)."),
                ("ok" if cook.max() < 1 else "warn", f"Points influents (distance de Cook) : {int((cook > 4 / n).sum())} observation(s) &gt; 4/n, maximum {cook.max():.2f}.")]
        conditions(diag, "Conditions d'application vérifiées après estimation")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(x=fitted, y=data[y].values, labels={"x": "Valeurs prédites", "y": "Valeurs observées"}, title="Observé en fonction du prédit")
            lo, hi = float(min(fitted.min(), data[y].min())), float(max(fitted.max(), data[y].max()))
            fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=RED, dash="dash"), name="y = x")
            show_fig(fig)
            th = stats.probplot(resid, dist="norm")
            fq = go.Figure()
            fq.add_scatter(x=th[0][0], y=th[0][1], mode="markers", marker=dict(color=BLUE), name="Résidus")
            fq.add_scatter(x=th[0][0], y=th[1][1] + th[1][0] * th[0][0], mode="lines", line=dict(color=RED), name="Droite normale")
            fq.update_layout(title="QQ-plot des résidus", xaxis_title="Quantiles théoriques", yaxis_title="Quantiles observés")
            show_fig(fq)
        with c2:
            fr = px.scatter(x=fitted, y=resid, labels={"x": "Valeurs prédites", "y": "Résidus"}, title="Résidus en fonction du prédit")
            fr.add_hline(y=0, line_color=RED, line_dash="dash")
            show_fig(fr)
            show_df(vt.round(3), hide_index=True)
        sig = [i for i in coefs.index if i != "Constante" and coefs.loc[i, "p-value"] < .05]
        interp("Interprétation",
               f"Le modèle explique <b>{fit.rsquared:.1%}</b> de la variance de {y} (R² ajusté {fit.rsquared_adj:.1%}) ; le test de Fisher global est {sig_txt(fit.f_pvalue)} (p = {pfmt(fit.f_pvalue)}).",
               ("Variables significatives au seuil de 5 % : <b>" + ", ".join(sig) + "</b>." if sig else "Aucune variable n'est significative au seuil de 5 %."),
               "À autres variables constantes, un accroissement d'une unité de X modifie Y du coefficient correspondant (pour une variable qualitative : écart par rapport à la modalité de référence).")
        section("Prédiction", "fa-wand-magic-sparkles")
        vals = {}
        cols = st.columns(min(4, len(xs)))
        for i, c in enumerate(xs):
            with cols[i % len(cols)]:
                if c in d.num:
                    vals[c] = st.number_input(c, value=float(data[c].mean()), key=f"pred_{c}")
                else:
                    opts = sorted(data[c].unique())
                    vals[c] = st.selectbox(c, opts, index=opts.index(data[c].mode().iloc[0]), key=f"pred_{c}")
        row = pd.DataFrame([vals])
        full = pd.concat([data[xs], row], ignore_index=True)
        Xn = design_matrix(d, full, xs).iloc[[-1]].reindex(columns=X.columns, fill_value=0.0)
        pr = fit.get_prediction(sm.add_constant(Xn, has_constant="add").values).summary_frame(alpha=.05)
        lo_x, hi_x = data[xs].select_dtypes("number").min(), data[xs].select_dtypes("number").max()
        out = [c for c in lo_x.index if not (lo_x[c] <= vals[c] <= hi_x[c])]
        if out:
            callout("warn", "Extrapolation hors de l'étendue observée pour : " + ", ".join(out) + ". Prédiction peu fiable.")
        vboxes([(fmt(pr["mean"].iloc[0], 3), f"{y} prédit", "fa-bullseye", "blue"),
                (f"[{fmt(pr['obs_ci_lower'].iloc[0], 2)} ; {fmt(pr['obs_ci_upper'].iloc[0], 2)}]", "Intervalle de prédiction à 95 %", "fa-arrows-left-right", "green")])
        if btn("Enregistrer ce modèle dans le journal", ":material/save:", key="ols_log"):
            log_action(f"Régression linéaire de {y} sur {', '.join(xs)} : R² = {fit.rsquared:.3f}, n = {n}.")
            notify("Modèle enregistré dans le journal.", "info")
            st.rerun()

    with t_log, guard():
        need(d.cat, "La régression logistique exige une variable à expliquer <b>qualitative binaire</b>.")
        cand = [c for c in d.cat if d.df[c].nunique() == 2]
        need(cand, "Aucune variable qualitative à exactement 2 modalités. Créez-en une (Lignes & colonnes › Découper en classes) "
                   "ou regroupez des modalités.")
        y = st.selectbox("Variable binaire à expliquer :", cand, key="lg_y")
        mods = sorted(d.df[y].dropna().unique())
        pos = st.selectbox("Modalité « événement » (codée 1) :", mods, index=len(mods) - 1)
        pool = [c for c in d.num + d.cat if c != y]
        xs = st.multiselect("Variables explicatives :", pool, default=[c for c in d.num][:4], key="lg_x")
        need(xs, "Sélectionnez au moins une variable explicative.")
        data = d.df[[y] + xs].dropna()
        X = design_matrix(d, data, xs)
        yb = (data[y] == pos).astype(int)
        n1, n0 = int(yb.sum()), int((1 - yb).sum())
        k = X.shape[1]
        checks = []
        if len(d.df) - len(data):
            checks.append(("warn", f"{len(d.df) - len(data)} ligne(s) incomplète(s) exclue(s)."))
        checks.append(("ok" if min(n0, n1) >= 10 * k else "warn" if min(n0, n1) >= 5 * k else "fail",
                       f"Événements : {n1}, non-événements : {n0}. Règle : au moins 10 observations de la classe rare par coefficient ({10 * k} requis)."))
        if len(data) < 50:
            checks.append(("warn", "Moins de 50 observations : estimation instable."))
        if not conditions(checks):
            raise Halt()
        try:
            fit = sm.Logit(yb.values, sm.add_constant(X, has_constant="add")).fit(disp=0, maxiter=200)
        except Exception as e:
            callout("fail", f"Estimation impossible (séparation parfaite ou colinéarité) : {e}")
            raise Halt()
        prob = fit.predict(sm.add_constant(X, has_constant="add"))
        thr = st.slider("Seuil de classement :", .05, .95, .5, .05)
        pred = (prob >= thr).astype(int)
        acc = (pred == yb).mean()
        auc = roc_auc_score(yb, prob)
        vboxes([(f"{fit.prsquared:.3f}", "Pseudo-R² de McFadden", "fa-bullseye", "blue"), (pfmt(fit.llr_pvalue), "p-value du test du rapport de vraisemblance", "fa-flask", "purple"),
                (f"{acc:.3f}", "Exactitude", "fa-check", "green"), (f"{auc:.3f}", "AUC", "fa-chart-area", "orange")])
        ci = fit.conf_int()
        tab = pd.DataFrame({"Coefficient": fit.params, "Écart-type": fit.bse, "z": fit.tvalues, "p-value": fit.pvalues,
                            "Odds ratio": np.exp(fit.params), "OR IC 95 % bas": np.exp(ci[0]), "OR IC 95 % haut": np.exp(ci[1])})
        tab.index = ["Constante"] + list(X.columns)
        section("Coefficients et odds ratios", "fa-table")
        show_df(tab.round(4))
        c1, c2 = st.columns(2)
        with c1:
            cm = confusion_matrix(yb, pred, labels=[0, 1])
            show_fig(px.imshow(pd.DataFrame(cm, index=["Réel : autre", f"Réel : {pos}"], columns=["Prédit : autre", f"Prédit : {pos}"]),
                               text_auto=True, color_continuous_scale="Blues", title="Matrice de confusion"))
        with c2:
            fpr, tpr, _ = roc_curve(yb, prob)
            fr = go.Figure()
            fr.add_scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {auc:.3f}", line=dict(color=BLUE))
            fr.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#94a3b8", dash="dash"), name="Hasard")
            fr.update_layout(title="Courbe ROC", xaxis_title="1 − spécificité", yaxis_title="Sensibilité")
            show_fig(fr)
        if k >= 2:
            vt = vif_table(X)
            conditions([("ok" if vt["VIF"].max() < 5 else "warn" if vt["VIF"].max() < 10 else "fail",
                         f"Colinéarité : VIF maximal = {vt['VIF'].max():.2f}.")], "Conditions vérifiées après estimation")
        sig = [i for i in tab.index if i != "Constante" and tab.loc[i, "p-value"] < .05]
        lines = [f"Le modèle est {sig_txt(fit.llr_pvalue)} globalement (p = {pfmt(fit.llr_pvalue)}) et classe correctement <b>{acc:.1%}</b> des observations (AUC = {auc:.2f})."]
        for i in sig[:4]:
            o = tab.loc[i, "Odds ratio"]
            lines.append(f"<b>{i}</b> : odds ratio = {o:.2f}, soit des chances de « {pos} » {'multipliées par ' + f'{o:.2f}' if o > 1 else 'divisées par ' + f'{1 / o:.2f}'} par unité (toutes choses égales par ailleurs).")
        interp("Interprétation", *lines)


# =============================================================================
# SONDAGES : TAILLE, TIRAGE, ESTIMATION
# =============================================================================
def allocate(Nh, n, weights, min_n=2):
    """Répartition de n unités entre strates (arrondi par plus fortes décimales, bornes min_n <= nh <= Nh)."""
    Nh = np.asarray(Nh, int)
    w = np.asarray(weights, float)
    raw = n * w / w.sum()
    lo = np.minimum(min_n, Nh)
    nh = np.clip(np.floor(raw).astype(int), lo, Nh)
    for _ in range(10 * len(Nh) + n):
        diff = n - nh.sum()
        if diff == 0:
            break
        if diff > 0:
            cand = np.where(nh < Nh)[0]
            if len(cand) == 0:
                break
            nh[cand[np.argmax((raw - nh)[cand])]] += 1
        else:
            cand = np.where(nh > lo)[0]
            if len(cand) == 0:
                break
            nh[cand[np.argmin((raw - nh)[cand])]] -= 1
    return nh


def pps_systematic(sizes, n, rng):
    """Tirage systématique à probabilités proportionnelles à la taille, sans remise (unités certaines gérées)."""
    sizes = np.asarray(sizes, float)
    N = len(sizes)
    pi = np.zeros(N)
    remaining, selected = np.arange(N), []
    n_rem = n
    while n_rem > 0 and len(remaining):
        step = sizes[remaining].sum() / n_rem
        cert = remaining[sizes[remaining] >= step]
        if len(cert) == 0:
            break
        selected += list(cert)
        pi[cert] = 1.0
        remaining = np.setdiff1d(remaining, cert)
        n_rem = n - len(selected)
    if n_rem > 0 and len(remaining):
        perm = rng.permutation(remaining)
        cum = np.cumsum(sizes[perm])
        step = cum[-1] / n_rem
        pts = rng.uniform(0, step) + step * np.arange(n_rem)
        pos = np.minimum(np.searchsorted(cum, pts, side="right"), len(perm) - 1)
        selected += list(perm[pos])
        pi[remaining] = n_rem * sizes[remaining] / sizes[remaining].sum()
    return np.array(selected, dtype=int), pi


def tab_taille(d):
    c1, c2 = st.columns(2)
    with c1:
        section("Estimer une proportion", "fa-percent")
        conf = st.selectbox("Niveau de confiance :", [.90, .95, .99], index=1, key="tp_conf")
        e = st.number_input("Marge d'erreur absolue souhaitée (ex. 0,05 = ±5 points) :", 0.001, 0.5, 0.05, 0.005, format="%.3f", key="tp_e")
        p = st.number_input("Proportion attendue p (0,5 = cas le plus défavorable) :", 0.01, 0.99, 0.5, 0.01, key="tp_p")
        N = st.number_input("Taille de la population N (0 = très grande / inconnue) :", 0, 100_000_000, 0, key="tp_N")
        deff = st.number_input("Effet de plan (1 pour un SAS, souvent 1,5 à 2 en grappes) :", 1.0, 10.0, 1.0, 0.1, key="tp_deff")
        nr = st.slider("Taux de non-réponse prévu :", 0.0, 0.5, 0.0, 0.05, key="tp_nr")
        z = stats.norm.ppf(1 - (1 - conf) / 2)
        n0 = z ** 2 * p * (1 - p) / e ** 2
        n1 = n0 / (1 + (n0 - 1) / N) if N > 0 else n0
        nf = int(np.ceil(n1 * deff / (1 - nr)))
        if N > 0 and nf > N:
            callout("warn", "L'échantillon calculé dépasse la population : réalisez un recensement.")
            nf = int(N)
        vboxes([(int(np.ceil(n0)), "n₀ (population infinie)", "fa-infinity", "blue"), (int(np.ceil(n1)), "n corrigé (population finie)", "fa-compress", "green"),
                (nf, "Taille finale à enquêter", "fa-users", "purple")])
        interp("Formule", f"n₀ = z²·p(1 − p) / e² avec z = {z:.3f}. Correction de population finie : n = n₀ / (1 + (n₀ − 1)/N). "
                          "Taille finale = n × effet de plan / (1 − non-réponse).")
    with c2:
        section("Estimer une moyenne", "fa-bullseye")
        conf = st.selectbox("Niveau de confiance :", [.90, .95, .99], index=1, key="tm_conf")
        sig = st.number_input("Écart-type attendu σ de la variable :", 0.0001, 1e9, 10.0, key="tm_s")
        e = st.number_input("Marge d'erreur absolue souhaitée :", 0.0001, 1e9, 2.0, key="tm_e")
        N = st.number_input("Taille de la population N (0 = très grande / inconnue) :", 0, 100_000_000, 0, key="tm_N")
        deff = st.number_input("Effet de plan :", 1.0, 10.0, 1.0, 0.1, key="tm_deff")
        nr = st.slider("Taux de non-réponse prévu :", 0.0, 0.5, 0.0, 0.05, key="tm_nr")
        z = stats.norm.ppf(1 - (1 - conf) / 2)
        n0 = (z * sig / e) ** 2
        n1 = n0 / (1 + n0 / N) if N > 0 else n0
        nf = int(np.ceil(n1 * deff / (1 - nr)))
        if N > 0 and nf > N:
            callout("warn", "L'échantillon calculé dépasse la population : réalisez un recensement.")
            nf = int(N)
        vboxes([(int(np.ceil(n0)), "n₀", "fa-infinity", "blue"), (int(np.ceil(n1)), "n corrigé", "fa-compress", "green"), (nf, "Taille finale", "fa-users", "purple")])
        callout("info", "σ est souvent inconnu : estimez-le par une enquête pilote ou une étude antérieure.")


def draw_sample(d, method, n, seed, **kw):
    """Retourne (échantillon, méta). Les poids sont les inverses des probabilités d'inclusion."""
    df = d.raw.copy()
    N = len(df)
    rng = np.random.default_rng(seed)
    meta = {"method": method, "N": N}
    if method == "Aléatoire simple sans remise":
        idx = rng.choice(N, n, replace=False)
        df["Poids_sondage"] = N / n
    elif method == "Systématique":
        order = np.arange(N) if kw.get("sort") in (None, "(ordre actuel de la base)") else np.argsort(d.df[kw["sort"]].values, kind="stable")
        k = N / n
        pos = np.floor(rng.uniform(0, k) + k * np.arange(n)).astype(int)
        idx = order[np.minimum(pos, N - 1)]
        df["Poids_sondage"] = N / n
        meta["step"] = k
    elif method == "Stratifié":
        sv = kw["strata"]
        grp = d.df.groupby(sv).indices
        names = list(grp)
        Nh = np.array([len(grp[g]) for g in names])
        alloc = kw["alloc"]
        if alloc.startswith("Proportionnelle"):
            w = Nh
        elif alloc.startswith("Égale"):
            w = np.ones(len(Nh))
        else:
            sd = np.array([max(d.df.iloc[grp[g]][kw["xvar"]].std(), 1e-9) for g in names])
            w = Nh * sd
        nh = allocate(Nh, n, w)
        idx = np.concatenate([rng.choice(grp[g], m, replace=False) for g, m in zip(names, nh)])
        wmap = {g: a / b for g, a, b in zip(names, Nh, nh)}
        df["Poids_sondage"] = d.df[sv].map(wmap)
        meta.update({"strata_var": sv, "Nh": dict(zip(names, Nh.tolist())), "nh": dict(zip(names, nh.tolist()))})
    elif method == "En grappes (1 degré)":
        cv = kw["cluster"]
        grp = d.df.groupby(cv).indices
        names = list(grp)
        M, m = len(names), n
        chosen = rng.choice(M, m, replace=False)
        idx = np.concatenate([grp[names[i]] for i in chosen])
        df["Poids_sondage"] = M / m
        meta.update({"cluster_var": cv, "M": M, "m": m, "chosen": [names[i] for i in chosen]})
    else:
        sv = kw["size"]
        sizes = d.df[sv].values.astype(float)
        idx, pi = pps_systematic(sizes, n, rng)
        df["Poids_sondage"] = 1 / np.where(pi > 0, pi, np.nan)
        meta["size_var"] = sv
    out = df.iloc[np.sort(idx)].copy()
    return out, meta


def tab_tirage(d):
    N = len(d.raw)
    callout("info", f"La <b>base de sondage</b> est la base active : <b>{N}</b> unités. Elle doit être exhaustive, sans doublon ni unité hors champ.")
    method = st.selectbox("Plan de sondage :", ["Aléatoire simple sans remise", "Systématique", "Stratifié",
                                                "En grappes (1 degré)", "À probabilités inégales (PPS)"])
    c1, c2 = st.columns(2)
    seed = c2.number_input("Graine aléatoire (reproductibilité) :", 0, 10 ** 9, 2026)
    kw, checks = {}, []
    if N < 2:
        need(False, "La base doit contenir au moins 2 unités.")
    n_label = "Nombre de grappes à tirer m :" if method.startswith("En grappes") else "Taille de l'échantillon n :"
    if method.startswith("En grappes"):
        need(d.cat, "Le tirage en grappes exige une variable qualitative définissant les grappes (village, école, région…).")
        kw["cluster"] = st.selectbox("Variable de grappe :", d.cat)
        M = d.df[kw["cluster"]].nunique()
        n = c1.number_input(n_label, 1, max(M - 1, 1), min(max(2, M // 4), max(M - 1, 1)))
        checks.append(("ok" if M >= 10 else "warn", f"{M} grappes dans la base" + ("." if M >= 10 else " (moins de 10 : précision faible, estimation de variance peu fiable).")))
        if M < 3:
            checks.append(("fail", "Il faut au moins 3 grappes pour en tirer et estimer la variance."))
        if n < 2:
            checks.append(("warn", "Une seule grappe tirée : variance inestimable (au moins 2 requises)."))
    else:
        n = c1.number_input(n_label, 1, N - 1, min(max(10, N // 10), N - 1))
        checks.append(("ok" if n >= 30 else "warn", f"n = {n}" + ("." if n >= 30 else " (moins de 30 : estimations peu précises).")))
        if d.raw.duplicated().any():
            checks.append(("warn", "La base contient des doublons : ils auraient plus de chances d'être tirés."))
    if method == "Systématique":
        kw["sort"] = st.selectbox("Trier la base avant le tirage (stratification implicite) :", ["(ordre actuel de la base)"] + d.num + d.cat)
        step = N / n
        checks.append(("info", f"Pas de sondage k = N/n = {step:.2f}" + ("" if abs(step - round(step)) < 1e-9 else " (non entier : pas fractionnaire utilisé, taille exacte garantie).")))
        checks.append(("warn", "Le tirage systématique est biaisé si la base présente une périodicité alignée sur le pas : vérifiez l'ordre ou triez."))
    if method == "Stratifié":
        need(d.cat, "Le tirage stratifié exige une variable qualitative de stratification.")
        kw["strata"] = st.selectbox("Variable de stratification :", d.cat)
        kw["alloc"] = st.selectbox("Allocation :", ["Proportionnelle (nh ∝ Nh)", "Égale (même nh partout)", "Optimale de Neyman (nh ∝ Nh·Sh)"])
        sizes = d.df[kw["strata"]].value_counts()
        H = len(sizes)
        if kw["alloc"].startswith("Optimale"):
            if d.num:
                kw["xvar"] = st.selectbox("Variable quantitative d'intérêt (pour Sh) :", d.num)
            else:
                checks.append(("fail", "L'allocation de Neyman exige une variable quantitative."))
        if H < 2:
            checks.append(("fail", "La variable de stratification n'a qu'une modalité."))
        elif n < 2 * H:
            checks.append(("fail", f"n = {n} est inférieur à 2 × {H} strates : il faut au moins 2 unités par strate pour estimer la variance."))
        if (sizes < 2).any():
            checks.append(("fail", "Une strate compte moins de 2 unités : regroupez-la avec une autre."))
        if H > 30:
            checks.append(("warn", f"{H} strates : plan très fragmenté."))
    if method.startswith("À probabilités"):
        need(d.num, "Le tirage PPS exige une variable de taille quantitative strictement positive.")
        kw["size"] = st.selectbox("Variable de taille (mesure de taille) :", d.num)
        sz = d.df[kw["size"]]
        if sz.isna().any() or (sz <= 0).any():
            checks.append(("fail", "La mesure de taille doit être strictement positive et sans valeur manquante pour toutes les unités."))
        elif (n * sz / sz.sum() >= 1).any():
            checks.append(("warn", f"{int((n * sz / sz.sum() >= 1).sum())} unité(s) de grande taille ont une probabilité d'inclusion 1 : elles sont tirées avec certitude."))
    if not conditions(checks, "Conditions du plan de sondage"):
        raise Halt()
    if btn("Tirer l'échantillon", ":material/casino:", key="draw"):
        try:
            smp, meta = draw_sample(d, method, int(n), int(seed), **kw)
            st.session_state.sample = (smp, meta)
            log_action(f"Tirage « {method} » : {len(smp)} unité(s) sur {N} (graine {seed}).")
        except Exception as e:
            callout("fail", f"Tirage impossible : {e}")
    if st.session_state.get("sample") is not None:
        smp, meta = st.session_state.sample
        section("Échantillon tiré", "fa-table-list")
        vboxes([(len(smp), "Unités tirées", "fa-users", "blue"), (f"{100 * len(smp) / N:.1f} %", "Taux de sondage", "fa-percent", "green"),
                (fmt(smp["Poids_sondage"].mean(), 2), "Poids moyen (1/π)", "fa-weight-hanging", "purple")])
        if "Nh" in meta:
            al = pd.DataFrame({"Strate": list(meta["Nh"]), "Nh (population)": list(meta["Nh"].values()), "nh (échantillon)": list(meta["nh"].values())})
            al["Taux de sondage"] = (al["nh (échantillon)"] / al["Nh (population)"]).round(3)
            show_df(al, hide_index=True)
        if "chosen" in meta:
            callout("info", "Grappes tirées : " + ", ".join(map(str, meta["chosen"])))
        show_df(smp.head(500), capture=False)
        c1, c2 = st.columns(2)
        with c1:
            btn("Télécharger l'échantillon (CSV)", ":material/download:", kind="download", data=smp.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"echantillon_{datetime.now():%Y%m%d_%H%M%S}.csv", mime="text/csv")
        with c2:
            if btn("Utiliser l'échantillon comme base active", ":material/swap_horiz:", key="use_sample"):
                st.session_state.last_design = {**meta, "pop_df": d.raw.copy()}
                commit(smp, f"Échantillon ({meta['method']}) défini comme base active ({len(smp)} unités).")
                st.session_state.roles["Poids_sondage"] = "Quantitative"
                st.session_state.sample = None
                notify("L'échantillon est la base active. Passez à l'onglet Estimation.")
                st.rerun()


def _ci(est, se, df_):
    q = stats.t.ppf(.975, df_) if df_ and df_ > 0 else 1.96
    return est - q * se, est + q * se


def tab_estimation(d):
    callout("info", "Les estimations s'appliquent à la <b>base active supposée être l'échantillon</b>. Indiquez le plan de sondage utilisé : "
                    "les variances diffèrent fortement selon le plan.")
    design = st.selectbox("Plan de sondage de l'enquête :", ["Aléatoire simple (ou systématique)", "Stratifié", "En grappes (1 degré)"], key="est_design")
    need(d.num or d.cat, "Aucune variable analysable.")
    kind = st.radio("Paramètre à estimer :", ["Moyenne / total d'une variable quantitative", "Proportion d'une modalité"], horizontal=True)
    if kind.startswith("Moyenne"):
        need(d.num, "Aucune variable quantitative.")
        v = st.selectbox("Variable d'intérêt :", d.num, key="est_v")
        yser = d.df[v]
        label = v
    else:
        need(d.cat, "Aucune variable qualitative.")
        v = st.selectbox("Variable qualitative :", d.cat, key="est_vq")
        mods = sorted(d.df[v].dropna().unique())
        mod = st.selectbox("Modalité d'intérêt :", mods)
        yser = (d.df[v] == mod).astype(float).where(d.df[v].notna())
        label = f"{v} = {mod}"
    prop = not kind.startswith("Moyenne")
    n_all = int(yser.notna().sum())
    checks = []
    if len(d.df) - n_all:
        checks.append(("warn", f"{len(d.df) - n_all} observation(s) sans valeur ignorée(s)."))
    ld = st.session_state.get("last_design")
    est = se = dfree = N_hat = None
    deff_note = ""
    if design.startswith("Aléatoire"):
        Ndef = int(ld["N"]) if ld and ld.get("method", "").startswith(("Aléatoire", "Systématique")) else 0
        N = st.number_input("Taille de la population N (0 = inconnue, correction de population finie ignorée) :", 0, 10 ** 9, Ndef, key="est_N_srs")
        y = yser.dropna()
        n = len(y)
        if n < 2:
            checks.append(("fail", "Au moins 2 observations sont nécessaires."))
        if N and N < n:
            checks.append(("fail", "N ne peut pas être inférieur à la taille de l'échantillon."))
        if not N:
            checks.append(("warn", "N inconnu : variance calculée sans correction de population finie (légèrement surestimée)."))
        if prop and n >= 2:
            ph = y.mean()
            if n * ph < 5 or n * (1 - ph) < 5:
                checks.append(("warn", "n·p̂ ou n·(1 − p̂) &lt; 5 : l'intervalle normal est peu fiable."))
        if not conditions(checks, "Conditions d'estimation"):
            raise Halt()
        f = n / N if N else 0
        est = y.mean()
        se = np.sqrt((1 - f) * (y.var(ddof=1)) / n)
        dfree = n - 1
        N_hat = N or None
        v_srs = se ** 2
    elif design.startswith("Stratifié"):
        need(d.cat, "Le plan stratifié exige une variable de stratification qualitative dans la base.")
        sv = st.selectbox("Variable de stratification :", d.cat, key="est_sv")
        grp = d.df.assign(_y=yser).dropna(subset=[sv, "_y"]).groupby(sv)["_y"]
        stt = grp.agg(["count", "mean", "var"]).rename(columns={"count": "nh", "mean": "mh", "var": "sh2"})
        default_Nh = ld["Nh"] if ld and ld.get("strata_var") == sv else {}
        base = pd.DataFrame({"Strate": stt.index, "Nh (effectif de la strate dans la population)": [default_Nh.get(g, 0) for g in stt.index]})
        st.caption("Renseignez la taille de chaque strate dans la population (connue d'après la base de sondage).")
        ed = editor(base, hide_index=True, disabled=["Strate"], key=f"nh_editor_{sv}")
        Nh = ed.iloc[:, 1].astype(float).values
        if (Nh <= 0).any():
            checks.append(("fail", "Renseignez un Nh strictement positif pour chaque strate."))
        elif (Nh < stt["nh"].values).any():
            checks.append(("fail", "Un Nh est inférieur à l'effectif échantillonné de la strate."))
        if (stt["nh"] < 2).any():
            checks.append(("fail", "Une strate compte moins de 2 observations : variance inestimable."))
        if len(stt) < 2:
            checks.append(("fail", "Au moins 2 strates sont nécessaires."))
        if not conditions(checks, "Conditions d'estimation"):
            raise Halt()
        N = Nh.sum()
        W = Nh / N
        fh = stt["nh"].values / Nh
        est = float((W * stt["mh"].values).sum())
        a = W ** 2 * (1 - fh) / stt["nh"].values
        se = float(np.sqrt((a * stt["sh2"].values).sum()))
        num = ((a * stt["sh2"].values).sum()) ** 2
        den = (((a * stt["sh2"].values) ** 2) / (stt["nh"].values - 1)).sum()
        dfree = num / den if den > 0 else stt["nh"].sum() - len(stt)
        N_hat = N
        n = int(stt["nh"].sum())
        y_all = yser.dropna()
        v_srs = (1 - n / N) * y_all.var(ddof=1) / n
        out = stt.copy()
        out["Nh"] = Nh
        out["Poids Wh"] = W.round(4)
        show_df(out.rename(columns={"nh": "nh", "mh": "Moyenne", "sh2": "Variance"}).round(4))
    else:
        need(d.cat, "Le plan en grappes exige une variable qualitative identifiant la grappe.")
        cv = st.selectbox("Variable identifiant la grappe :", d.cat, key="est_cv")
        tmp = d.df.assign(_y=yser).dropna(subset=[cv, "_y"])
        g = tmp.groupby(cv)["_y"].agg(["sum", "count"])
        m = len(g)
        Mdef = int(ld["M"]) if ld and ld.get("cluster_var") == cv else 0
        M = st.number_input("Nombre total de grappes M dans la population :", 0, 10 ** 8, Mdef, key="est_M")
        if m < 2:
            checks.append(("fail", "Au moins 2 grappes sont nécessaires pour estimer la variance."))
        elif m < 10:
            checks.append(("warn", f"Seulement {m} grappes : estimation de variance peu stable."))
        if M and M < m:
            checks.append(("fail", "M ne peut pas être inférieur au nombre de grappes de l'échantillon."))
        if not M:
            checks.append(("warn", "M inconnu : correction de population finie ignorée et total non estimable."))
        if not conditions(checks, "Conditions d'estimation"):
            raise Halt()
        f1 = m / M if M else 0
        ysum, mi = g["sum"].values, g["count"].values
        est = ysum.sum() / mi.sum()
        mbar = mi.mean()
        se = float(np.sqrt((1 - f1) / (m * mbar ** 2) * ((ysum - est * mi) ** 2).sum() / (m - 1)))
        dfree = m - 1
        n = int(mi.sum())
        y_all = yser.dropna()
        v_srs = y_all.var(ddof=1) / n
        N_hat = None
        if M and not prop:
            tot = M * ysum.mean()
            se_t = M * np.sqrt((1 - f1) * ysum.var(ddof=1) / m)
            lo, hi = _ci(tot, se_t, dfree)
            callout("info", f"Total estimé par expansion (M/m)·Σy : <b>{fmt(tot, 2)}</b>, erreur-type {fmt(se_t, 2)}, IC 95 % [{fmt(lo, 2)} ; {fmt(hi, 2)}].")
    lo, hi = _ci(est, se, dfree)
    deff = se ** 2 / v_srs if v_srs > 0 else np.nan
    vboxes([((f"{est:.2%}" if prop else fmt(est, 3)), "Estimation", "fa-bullseye", "blue"), ((f"{se:.2%}" if prop else fmt(se, 3)), "Erreur-type", "fa-arrows-left-right", "green"),
            (f"[{lo:.2%} ; {hi:.2%}]" if prop else f"[{fmt(lo, 3)} ; {fmt(hi, 3)}]", "IC à 95 %", "fa-ruler-horizontal", "purple"),
            (fmt(100 * se / abs(est), 1) + " %" if est else "n.d.", "Coefficient de variation", "fa-percent", "orange"), (fmt(deff, 2), "Effet de plan (deff)", "fa-sitemap", "teal")])
    if N_hat and not prop:
        callout("info", f"Total estimé N·ȳ = <b>{fmt(N_hat * est, 2)}</b> (erreur-type {fmt(N_hat * se, 2)}).")
    interp("Interprétation",
           f"Pour <b>{label}</b>, l'estimation est <b>{(f'{est:.2%}' if prop else fmt(est, 3))}</b> avec un intervalle de confiance à 95 % de "
           f"{(f'[{lo:.2%} ; {hi:.2%}]' if prop else f'[{fmt(lo, 3)} ; {fmt(hi, 3)}]')} (loi de Student à {dfree:.1f} ddl).",
           f"L'effet de plan vaut <b>{fmt(deff, 2)}</b> : " + ("le plan est plus précis qu'un tirage aléatoire simple de même taille." if deff < .98 else "le plan est équivalent à un tirage aléatoire simple." if deff <= 1.02
                                                           else "le plan est moins précis qu'un tirage aléatoire simple de même taille (typique des grappes)."),
           "Le niveau de précision dépend du plan : une variance calculée comme si l'échantillon était aléatoire simple serait fausse pour un plan stratifié ou en grappes.")
    if st.button("Consigner cette estimation dans le journal"):
        log_action(f"Estimation ({design}) de {label} : {est:.4f} ± {se:.4f}.")
        notify("Estimation consignée.", "info")
        st.rerun()


def page_sondages():
    d = get_ctx()
    page_title("Sondages", "Taille d'échantillon, tirage et estimation selon le plan", "fa-dice")
    t1, t2, t3 = st.tabs(["Taille d'échantillon", "Tirage", "Estimation"])
    with t1, guard():
        tab_taille(d)
    with t2, guard():
        tab_tirage(d)
    with t3, guard():
        tab_estimation(d)


# =============================================================================
# SÉRIES TEMPORELLES
# =============================================================================
FREQS = {"Journalière": ("D", 7), "Hebdomadaire": ("W", 52), "Mensuelle": ("MS", 12),
         "Trimestrielle": ("QS", 4), "Annuelle": ("YS", 1)}


def guess_freq(idx):
    gaps = pd.Series(idx).sort_values().diff().dt.days.dropna()
    if gaps.empty:
        return "Mensuelle"
    g = gaps.median()
    return ("Journalière" if g <= 1.5 else "Hebdomadaire" if g <= 8 else "Mensuelle" if g <= 35 else "Trimestrielle" if g <= 95 else "Annuelle")


def adf_kpss(x):
    x = pd.Series(x).dropna()
    rows = []
    if len(x) >= 8 and x.std() > 0:
        a = adfuller(x, autolag="AIC")
        rows.append(("ADF (H0 : racine unitaire)", a[0], a[1], "stationnaire" if a[1] < .05 else "non stationnaire"))
        try:
            k = kpss(x, regression="c", nlags="auto")
            rows.append(("KPSS (H0 : stationnarité)", k[0], k[1], "stationnaire" if k[1] >= .05 else "non stationnaire"))
        except Exception:
            pass
    return pd.DataFrame(rows, columns=["Test", "Statistique", "p-value", "Conclusion (5 %)"])


def acf_fig(x, title, partial=False):
    x = np.asarray(pd.Series(x).dropna(), float)
    nl = int(min(36, len(x) // 2 - 1))
    vals = pacf(x, nlags=nl, method="ywm") if partial else acf(x, nlags=nl, fft=True)
    b = 1.96 / np.sqrt(len(x))
    fig = go.Figure()
    fig.add_bar(x=list(range(1, nl + 1)), y=vals[1:], marker_color=BLUE, name="ACF" if not partial else "PACF")
    fig.add_hline(y=b, line_dash="dash", line_color=RED)
    fig.add_hline(y=-b, line_dash="dash", line_color=RED)
    fig.update_layout(title=title, xaxis_title="Retard", yaxis_title="Corrélation", showlegend=False)
    return fig


def season_pos(idx, label, s):
    if isinstance(idx, pd.DatetimeIndex):
        if label == "Mensuelle":
            return idx.month
        if label == "Trimestrielle":
            return idx.quarter
        if label == "Journalière" and s == 7:
            return idx.dayofweek + 1
    return (np.arange(len(idx)) % max(s, 1)) + 1


def ts_forecast(y, spec, h):
    """Ajuste un modèle sur y et prévoit h pas. Retourne (fitted, DataFrame[mean, lo, hi], aic, résidus)."""
    kind, s = spec["kind"], spec.get("s", 1)
    n = len(y)
    if kind == "Naïf":
        fc = np.repeat(y.iloc[-1], h)
        return y.shift(1), pd.DataFrame({"mean": fc, "lo": np.nan, "hi": np.nan}), np.nan, (y - y.shift(1)).dropna()
    if kind == "Naïf saisonnier":
        fc = np.array([y.iloc[n - s + (i % s)] for i in range(h)])
        return y.shift(s), pd.DataFrame({"mean": fc, "lo": np.nan, "hi": np.nan}), np.nan, (y - y.shift(s)).dropna()
    if kind in ("Lissage exponentiel simple", "Holt (tendance)", "Holt-Winters"):
        kw = dict(error="add", trend=None, seasonal=None)
        if kind != "Lissage exponentiel simple":
            kw.update(trend="add", damped_trend=spec.get("damped", False))
        if kind == "Holt-Winters":
            kw.update(seasonal=spec["seasonal"], seasonal_periods=s)
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        res = ETSModel(y, **kw).fit(disp=False)
        pr = res.get_prediction(start=n, end=n + h - 1).summary_frame(alpha=.05)
        out = pd.DataFrame({"mean": pr["mean"].values, "lo": pr["pi_lower"].values, "hi": pr["pi_upper"].values})
        return res.fittedvalues, out, res.aic, res.resid
    order = (spec["p"], spec["d"], spec["q"])
    seas = (spec["P"], spec["D"], spec["Q"], s) if kind == "SARIMA" else (0, 0, 0, 0)
    res = SARIMAX(y, order=order, seasonal_order=seas, trend="c" if (spec["d"] == 0 and (kind == "ARIMA" or spec["D"] == 0)) else None,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)
    fc = res.get_forecast(h).summary_frame(alpha=.05)
    out = pd.DataFrame({"mean": fc["mean"].values, "lo": fc["mean_ci_lower"].values, "hi": fc["mean_ci_upper"].values})
    return res.fittedvalues, out, res.aic, res.resid


def metrics(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    e = a - p
    mape = np.mean(np.abs(e / a)) * 100 if (a != 0).all() else np.nan
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))), "MAPE (%)": mape}


def page_series():
    d = get_ctx()
    page_title("Séries temporelles", "Décomposition, stationnarité, ACF/PACF, lissage et ARIMA", "fa-timeline")
    need(d.num, "Une série temporelle exige une variable <b>quantitative</b> observée dans le temps.")
    c1, c2, c3 = st.columns(3)
    opts = d.dates + ["(pas de colonne de dates : ordre des lignes)"]
    dcol = c1.selectbox("Colonne de dates :", opts)
    v = c2.selectbox("Variable observée :", d.num)
    use_dates = dcol in d.dates
    if use_dates:
        tt = d.df[[dcol, v]].dropna(subset=[dcol])
        need(len(tt) >= 10, "Moins de 10 dates valides.")
        auto = guess_freq(tt[dcol])
        fl = c3.selectbox("Fréquence :", list(FREQS), index=list(FREQS).index(auto))
        agg = st.radio("Si plusieurs observations par période :", ["moyenne", "somme"], horizontal=True)
        rule, s_def = FREQS[fl]
        g = tt.groupby(dcol)[v].agg("mean" if agg == "moyenne" else "sum")
        ser = g.resample(rule).mean() if agg == "moyenne" else g.resample(rule).sum(min_count=1)
        miss = int(ser.isna().sum())
        interpolate = st.checkbox(f"Interpoler linéairement les {miss} période(s) manquante(s)", value=True) if miss else False
        if miss and interpolate:
            ser = ser.interpolate(limit_direction="both")
        elif miss:
            ser = ser.dropna()
    else:
        fl = "Sans date"
        s_def, miss, interpolate = 1, 0, False
        ser = pd.Series(d.df[v].dropna().values)
    s = int(st.number_input("Période saisonnière s (nombre d'observations par cycle ; 1 = pas de saisonnalité) :", 1, 400, int(s_def)))
    ser = ser.astype(float)
    n = len(ser)
    checks = []
    if n < 10:
        checks.append(("fail", f"{n} observations : trop peu pour une analyse (au moins 10, idéalement 30 ou plus)."))
    elif n < 30:
        checks.append(("warn", f"{n} observations : modèles ARIMA peu fiables en dessous de 30."))
    else:
        checks.append(("ok", f"{n} observations."))
    if miss:
        checks.append(("warn" if interpolate else "fail", f"{miss} période(s) manquante(s)" + (" interpolée(s)." if interpolate else " non comblée(s) : la série n'est plus régulière, cochez l'interpolation.")))
    if ser.std() == 0:
        checks.append(("fail", "La série est constante."))
    seasonal_ok = s >= 2 and n >= 2 * s
    if s >= 2 and n < 2 * s:
        checks.append(("warn", f"Moins de 2 cycles complets ({n} &lt; {2 * s}) : décomposition et modèles saisonniers indisponibles."))
    if s >= 2 and seasonal_ok:
        checks.append(("ok", f"{n // s} cycles complets disponibles pour la saisonnalité (s = {s})."))
    if not conditions(checks):
        raise Halt()
    positive = bool((ser > 0).all())
    x_axis = ser.index if use_dates else np.arange(1, n + 1)
    vboxes([(n, "Observations", "fa-hashtag", "blue"), (fl, "Fréquence", "fa-clock", "green"), (s, "Période s", "fa-rotate", "purple"),
            (fmt(ser.mean(), 2), "Moyenne", "fa-bullseye", "orange")])
    t_ser, t_dec, t_sta, t_mod = st.tabs(["Série", "Décomposition", "Stationnarité & ACF/PACF", "Modèles & prévisions"])

    with t_ser, guard():
        fig = go.Figure()
        fig.add_scatter(x=x_axis, y=ser.values, mode="lines", name=v, line=dict(color=BLUE))
        w = st.slider("Fenêtre de moyenne mobile (0 = aucune) :", 0, max(3, min(60, n // 3)), s if s >= 2 and seasonal_ok else 0)
        if w >= 2:
            fig.add_scatter(x=x_axis, y=ser.rolling(w, center=True).mean().values, mode="lines", name=f"Moyenne mobile ({w})", line=dict(color=RED, width=3))
        fig.update_layout(title=f"Évolution de {v}", xaxis_title="Temps" if use_dates else "Observation", yaxis_title=v)
        show_fig(fig)
        if seasonal_ok:
            pos = season_pos(ser.index, fl, s)
            show_fig(px.box(x=pos, y=ser.values, labels={"x": "Position dans le cycle", "y": v}, title="Profil saisonnier (distribution par position dans le cycle)"))

    with t_dec, guard():
        if not seasonal_ok:
            callout("fail", "La décomposition saisonnière exige s ≥ 2 et au moins 2 cycles complets.")
        else:
            mdl = st.radio("Modèle :", ["additive", "multiplicative"], horizontal=True,
                           format_func=lambda m: "Additif (amplitude saisonnière constante)" if m == "additive" else "Multiplicatif (amplitude proportionnelle au niveau)")
            if mdl == "multiplicative" and not positive:
                callout("fail", "Le modèle multiplicatif exige une série strictement positive.")
            else:
                dec = seasonal_decompose(ser, model=mdl, period=s)
                fig = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=("Série", "Tendance", "Saisonnalité", "Résidus"), vertical_spacing=.06)
                for i, (comp, col) in enumerate([(dec.observed, BLUE), (dec.trend, RED), (dec.seasonal, GREEN), (dec.resid, PURPLE)], 1):
                    fig.add_scatter(x=x_axis, y=comp.values, mode="lines", line=dict(color=col), showlegend=False, row=i, col=1)
                fig.update_layout(height=780, title="Décomposition saisonnière")
                show_fig(fig)
                R = dec.resid.dropna()
                T, S = dec.trend.dropna(), dec.seasonal
                ft = max(0, 1 - R.var() / (T.loc[R.index] + R).var()) if mdl == "additive" else max(0, 1 - np.log(dec.resid.dropna()).var() / np.log((dec.trend * dec.resid).dropna()).var())
                fs = max(0, 1 - R.var() / (S.loc[R.index] + R).var()) if mdl == "additive" else max(0, 1 - np.log(R).var() / np.log((dec.seasonal * dec.resid).dropna()).var())
                interp("Lecture", f"Force de la tendance : <b>{ft:.2f}</b> ; force de la saisonnalité : <b>{fs:.2f}</b> (0 = absente, 1 = très marquée).",
                       "Si l'amplitude des oscillations croît avec le niveau, préférez le modèle multiplicatif ; les résidus ne doivent montrer aucune structure.")

    with t_sta, guard():
        versions = {"Série brute": ser}
        d1 = ser.diff().dropna()
        versions["Différence première (d = 1)"] = d1
        if seasonal_ok:
            versions[f"Différence saisonnière (D = 1, s = {s})"] = ser.diff(s).dropna()
            versions["Différences première et saisonnière"] = ser.diff(s).diff().dropna()
        pick = st.selectbox("Série analysée :", list(versions))
        x = versions[pick]
        if len(x) < 8:
            callout("fail", "Série trop courte après différenciation.")
        else:
            tab = adf_kpss(x)
            show_df(tab.round(4), hide_index=True)
            if len(tab) == 2:
                ok_adf, ok_kp = tab.iloc[0, 2] < .05, tab.iloc[1, 2] >= .05
                if ok_adf and ok_kp:
                    callout("ok", "ADF et KPSS concordent : la série est <b>stationnaire</b>.")
                elif not ok_adf and not ok_kp:
                    callout("warn", "ADF et KPSS concordent : la série est <b>non stationnaire</b> ; différenciez (d = 1) et/ou saisonnièrement (D = 1).")
                else:
                    callout("warn", "Les deux tests divergent (stationnarité autour d'une tendance ou petit échantillon) : examinez aussi les graphiques.")
            c1, c2 = st.columns(2)
            with c1:
                show_fig(acf_fig(x, "Autocorrélation (ACF)"))
            with c2:
                show_fig(acf_fig(x, "Autocorrélation partielle (PACF)", partial=True))
            interp("Aide à l'identification (ARIMA)",
                   "ACF qui s'annule après le retard q et PACF qui décroît : processus <b>MA(q)</b>. PACF qui s'annule après p et ACF qui décroît : <b>AR(p)</b>. "
                   "Les deux décroissent lentement : série non stationnaire. Des pics aux retards multiples de s indiquent une saisonnalité (P, Q).",
                   "Les barres hors des tirets rouges (±1,96/√n) sont significatives au seuil de 5 %.")

    with t_mod, guard():
        kinds = ["Naïf", "Lissage exponentiel simple", "Holt (tendance)", "Holt-Winters", "ARIMA", "SARIMA"]
        kind = st.selectbox("Modèle :", kinds, index=3 if seasonal_ok else 2)
        spec = {"kind": kind, "s": s}
        errs = []
        if kind == "Holt-Winters":
            if not seasonal_ok:
                errs.append("Holt-Winters exige s ≥ 2 et au moins 2 cycles complets.")
            sea = st.radio("Saisonnalité :", ["add", "mul"], horizontal=True, format_func=lambda m: "additive" if m == "add" else "multiplicative")
            if sea == "mul" and not positive:
                errs.append("La saisonnalité multiplicative exige une série strictement positive.")
            spec["seasonal"] = sea
        if kind in ("Holt (tendance)", "Holt-Winters"):
            spec["damped"] = st.checkbox("Tendance amortie", value=False)
        if kind == "SARIMA" and not seasonal_ok:
            errs.append("SARIMA exige s ≥ 2 et au moins 2 cycles complets (sinon utilisez ARIMA).")
        if kind in ("ARIMA", "SARIMA"):
            auto_d = 1 if (len(adf_kpss(ser)) and adf_kpss(ser).iloc[0, 2] >= .05) else 0
            cols = st.columns(6 if kind == "SARIMA" else 3)
            spec["p"] = int(cols[0].number_input("p (AR)", 0, 5, 1))
            spec["d"] = int(cols[1].number_input("d (différenciation)", 0, 2, auto_d))
            spec["q"] = int(cols[2].number_input("q (MA)", 0, 5, 1))
            if kind == "SARIMA":
                spec["P"] = int(cols[3].number_input("P", 0, 3, 0))
                spec["D"] = int(cols[4].number_input("D", 0, 2, 1))
                spec["Q"] = int(cols[5].number_input("Q", 0, 3, 1))
            st.caption(f"d suggéré par le test ADF sur la série brute : {auto_d}.")
        c1, c2 = st.columns(2)
        ht = int(c1.number_input("Observations réservées au test (hold-out) :", 0, max(1, n // 2), min(max(s, 6) if s > 1 else 6, n // 4)))
        h = int(c2.number_input("Horizon de prévision :", 1, max(1, 3 * max(s, 4)), min(max(s, 6), 24)))
        if kind in ("ARIMA", "SARIMA"):
            grid = st.checkbox("Rechercher les meilleurs paramètres (grille p, q ≤ 2 selon l'AIC)")
        else:
            grid = False
        if ht >= n - 10:
            errs.append("Le jeu de test est trop grand : il doit rester au moins 10 observations pour l'apprentissage.")
        for e in errs:
            callout("fail", e)
        if not errs and btn("Estimer le modèle et prévoir", ":material/query_stats:", key="ts_go"):
            with st.spinner("Estimation en cours…"):
                try:
                    if grid:
                        best = None
                        rows = []
                        for p_ in range(3):
                            for q_ in range(3):
                                for P_ in ([0, 1] if kind == "SARIMA" else [0]):
                                    for Q_ in ([0, 1] if kind == "SARIMA" else [0]):
                                        sp = dict(spec, p=p_, q=q_, P=P_, Q=Q_)
                                        try:
                                            aic = ts_forecast(ser, sp, 1)[2]
                                            rows.append((p_, spec["d"], q_, P_, Q_, aic))
                                            if best is None or aic < best[0]:
                                                best = (aic, sp)
                                        except Exception:
                                            continue
                        if best is None:
                            raise ValueError("aucune combinaison n'a pu être estimée")
                        spec = best[1]
                        gt = pd.DataFrame(rows, columns=["p", "d", "q", "P", "Q", "AIC"]).sort_values("AIC").head(5)
                        callout("info", f"Meilleure combinaison selon l'AIC : p = {spec['p']}, d = {spec['d']}, q = {spec['q']}" + (f", P = {spec['P']}, D = {spec['D']}, Q = {spec['Q']}" if kind == "SARIMA" else "") + ".")
                        show_df(gt.round(2), hide_index=True)
                    result = {}
                    if ht > 0:
                        tr, te = ser.iloc[:-ht], ser.iloc[-ht:]
                        _, fte, _, _ = ts_forecast(tr, spec, ht)
                        result["test"] = (te, fte["mean"].values, metrics(te.values, fte["mean"].values))
                    fit, fc, aic, resid = ts_forecast(ser, spec, h)
                    result.update(fit=fit, fc=fc, aic=aic, resid=resid)
                    st.session_state.ts_result = result
                    log_action(f"Série {v} : modèle {kind} estimé (n = {n}, s = {s}).")
                except Exception as e:
                    st.session_state.ts_result = None
                    callout("fail", f"Estimation impossible : {e}")
        r = st.session_state.get("ts_result")
        if r:
            if "test" in r:
                te, pred, m = r["test"]
                vboxes([(fmt(m["RMSE"], 3), "RMSE (test)", "fa-ruler", "blue"), (fmt(m["MAE"], 3), "MAE (test)", "fa-ruler-horizontal", "green"),
                        (fmt(m["MAPE (%)"], 2) + " %" if not np.isnan(m["MAPE (%)"]) else "n.d.", "MAPE (test)", "fa-percent", "purple"),
                        (fmt(r["aic"], 1), "AIC", "fa-calculator", "orange")])
            fc = r["fc"]
            if use_dates:
                fidx = pd.date_range(ser.index[-1], periods=len(fc) + 1, freq=FREQS[fl][0])[1:]
            else:
                fidx = np.arange(n + 1, n + len(fc) + 1)
            fig = go.Figure()
            fig.add_scatter(x=x_axis, y=ser.values, mode="lines", name="Observé", line=dict(color=BLUE))
            if "test" in r:
                te, pred, _ = r["test"]
                tx = te.index if use_dates else np.arange(n - len(te) + 1, n + 1)
                fig.add_scatter(x=tx, y=pred, mode="lines", name="Prévision sur la période test", line=dict(color=ORANGE, dash="dot", width=3))
            fig.add_scatter(x=fidx, y=fc["mean"], mode="lines", name="Prévision", line=dict(color=RED, width=3))
            if fc["lo"].notna().all():
                fig.add_scatter(x=list(fidx) + list(fidx)[::-1], y=list(fc["hi"]) + list(fc["lo"])[::-1], fill="toself", fillcolor="rgba(225,29,72,.15)",
                                line=dict(color="rgba(0,0,0,0)"), name="Intervalle de prévision à 95 %")
            fig.update_layout(title=f"Prévision de {v} avec le modèle {kind}", yaxis_title=v)
            show_fig(fig)
            res = r["resid"].dropna()
            if len(res) > 8:
                lags = int(min(10 if s <= 1 else 2 * s, len(res) // 5))
                lb = acorr_ljungbox(res, lags=[max(lags, 1)], return_df=True)["lb_pvalue"].iloc[0]
                sh = shapiro_p(res)
                conditions([("ok" if lb >= .05 else "warn", f"Ljung-Box (absence d'autocorrélation des résidus) : p = {pfmt(lb)}" + ("." if lb >= .05 else " : il reste de l'information, enrichissez le modèle.")),
                            ("ok" if not np.isnan(sh) and sh >= .05 else "warn", f"Normalité des résidus (Shapiro-Wilk) : p = {pfmt(sh) if not np.isnan(sh) else 'n.d.'} (conditionne la validité des intervalles).")],
                           "Diagnostic des résidus")
                c1, c2 = st.columns(2)
                with c1:
                    show_fig(px.line(x=list(range(len(res))), y=res.values, labels={"x": "Observation", "y": "Résidu"}, title="Résidus"))
                with c2:
                    show_fig(acf_fig(res, "ACF des résidus"))
            out = pd.DataFrame({"Période": fidx, "Prévision": fc["mean"].round(3), "Borne basse": fc["lo"].round(3), "Borne haute": fc["hi"].round(3)})
            show_df(out, hide_index=True)
            btn("Télécharger les prévisions (CSV)", ":material/download:", kind="download", data=out.to_csv(index=False).encode("utf-8-sig"),
                file_name="previsions.csv", mime="text/csv")
        section("Comparaison rapide de modèles (jeu de test)", "fa-ranking-star")
        if ht < 3:
            callout("info", "Réservez au moins 3 observations de test pour comparer les modèles.")
        elif btn("Comparer les modèles sur la période test", ":material/compare_arrows:", key="ts_bench"):
            tr, te = ser.iloc[:-ht], ser.iloc[-ht:]
            d_auto = 1 if adf_kpss(tr).iloc[0, 2] >= .05 else 0
            cands = [("Naïf", {"kind": "Naïf"}), ("Lissage exponentiel simple", {"kind": "Lissage exponentiel simple"}),
                     ("Holt (tendance)", {"kind": "Holt (tendance)"}), (f"ARIMA(1,{d_auto},1)", {"kind": "ARIMA", "p": 1, "d": d_auto, "q": 1})]
            if seasonal_ok:
                cands += [("Naïf saisonnier", {"kind": "Naïf saisonnier"}),
                          ("Holt-Winters additif", {"kind": "Holt-Winters", "seasonal": "add"}),
                          (f"SARIMA(1,{d_auto},1)(0,1,1)[{s}]", {"kind": "SARIMA", "p": 1, "d": d_auto, "q": 1, "P": 0, "D": 1, "Q": 1})]
                if positive:
                    cands.append(("Holt-Winters multiplicatif", {"kind": "Holt-Winters", "seasonal": "mul"}))
            rows = []
            with st.spinner("Comparaison en cours…"):
                for name, sp in cands:
                    try:
                        _, f, _, _ = ts_forecast(tr, dict(sp, s=s), ht)
                        rows.append({"Modèle": name, **metrics(te.values, f["mean"].values)})
                    except Exception:
                        rows.append({"Modèle": name, "RMSE": np.nan, "MAE": np.nan, "MAPE (%)": np.nan})
            cmp_ = pd.DataFrame(rows).sort_values("RMSE")
            show_df(cmp_.round(3), hide_index=True)
            best = cmp_.dropna().iloc[0]["Modèle"] if cmp_.dropna().shape[0] else "aucun"
            interp("Lecture", f"Meilleur modèle sur les {ht} dernières observations : <b>{best}</b>. Un modèle sophistiqué doit battre les méthodes naïves pour justifier sa complexité.")


# =============================================================================
# RAPPORT WORD (ajout des sorties de chaque page, puis génération du .docx)
# =============================================================================
KIND_LABEL = {"fig": "Graphique", "table": "Tableau", "text": "Interprétation", "cond": "Conditions"}
STATUS_LABEL = {"ok": "Satisfaite", "warn": "À surveiller", "fail": "Non satisfaite", "info": "Information"}


def fig_to_png(fig):
    """Image PNG d'un graphique Plotly (nécessite kaleido) ; None si la conversion est impossible."""
    try:
        f = go.Figure(fig)
        f.update_layout(template="plotly_white", font=dict(family="Arial, Helvetica, sans-serif", color=TEXT))
        return f.to_image(format="png", width=1000, height=560, scale=2)
    except Exception:
        return None


def report_controls():
    """Bloc affiché sous le titre de chaque page : ajoute ses sorties au rapport."""
    buf = st.session_state.get("_buf", [])
    page = st.session_state.get("_page", "Analyse")
    n_in = len(st.session_state.get("report_items", []))
    with st.expander(f"Ajouter cette analyse au rapport Word   ({n_in} élément(s) déjà dans le rapport)"):
        mode = st.radio("Que voulez-vous ajouter ?", ["Tout ce qui est affiché sur la page", "Je choisis les éléments"],
                        key=f"rc_mode_{page}")
        labels = [f"{i + 1}. {KIND_LABEL[b['kind']]} : {b['title'][:80]}" for i, b in enumerate(buf)]
        chosen = st.multiselect("Éléments à ajouter :", labels, key=f"rc_sel_{page}") if mode.startswith("Je") else labels
        if btn("Ajouter au rapport", ":material/note_add:", key=f"rc_add_{page}"):
            if not chosen:
                callout("warn", "Aucun élément sélectionné.")
            else:
                items, no_img = st.session_state.setdefault("report_items", []), 0
                for lab in chosen:
                    b = buf[labels.index(lab)]
                    it = {"section": page, "kind": b["kind"], "title": b["title"]}
                    if b["kind"] == "fig":
                        it["png"] = fig_to_png(b["fig"])
                        no_img += it["png"] is None
                    elif b["kind"] == "table":
                        it["df"] = b["df"]
                    elif b["kind"] == "text":
                        it["paras"] = b["paras"]
                    else:
                        it["rows"] = b["rows"]
                    items.append(it)
                log_action(f"Rapport Word : {len(chosen)} élément(s) ajouté(s) depuis « {page} ».")
                if no_img:
                    notify(f"{len(chosen)} élément(s) ajouté(s), mais {no_img} graphique(s) n'ont pas pu être convertis en image "
                           "(installez kaleido==0.2.1 avec plotly &lt; 6) : ils seront remplacés par une note dans le Word.", "warn")
                else:
                    notify(f"{len(chosen)} élément(s) ajouté(s) au rapport. Ouvrez « Rapport Word » pour générer le document.")
                st.rerun()


def _fmt_cell(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        a = abs(float(v))
        if a != 0 and (a < 1e-3 or a >= 1e7):
            return f"{v:.4g}".replace(".", ",").replace("-", "\u2212")
        return f"{v:,.4f}".rstrip("0").rstrip(".").replace(",", "\u00a0").replace(".", ",").replace("-", "\u2212")
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.strftime("%Y-%m-%d")
    return str(v)


def build_docx(items, o):
    """Construit le document Word (python-docx) à partir des éléments choisis."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    color = o["style"].startswith("Couleur")
    ACC = RGBColor(0x1D, 0x4E, 0xD8) if color else RGBColor(0, 0, 0)
    HEAD_FILL, HEAD_TXT = ("2563EB", RGBColor(255, 255, 255)) if color else ("D9D9D9", RGBColor(0, 0, 0))
    ZEBRA, NOTE_FILL, NOTE_BAR = ("EEF3FE", "EEF3FE", "7C3AED") if color else ("F2F2F2", "F2F2F2", "000000")

    doc = Document()
    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.2)

    def set_font(style, size, bold=None, rgb=None):
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        if bold is not None:
            style.font.bold = bold
        if rgb is not None:
            style.font.color.rgb = rgb
        rpr = style.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), "Calibri")

    set_font(doc.styles["Normal"], 11)
    set_font(doc.styles["Title"], 24, True, ACC)
    set_font(doc.styles["Heading 1"], 16, True, ACC)
    set_font(doc.styles["Heading 2"], 13, True, ACC)
    set_font(doc.styles["List Bullet"], 10.5)

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tcPr.append(shd)

    def left_bar(cell, rgb):
        tcPr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        for side, sz, col in (("top", 0, "auto"), ("left", 24, rgb), ("bottom", 0, "auto"), ("right", 0, "auto")):
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:val"), "single" if sz else "nil")
            if sz:
                e.set(qn("w:sz"), str(sz))
                e.set(qn("w:space"), "0")
                e.set(qn("w:color"), col)
            b.append(e)
        tcPr.append(b)

    # ----- en-tête du document -----
    doc.add_paragraph(o["title"], style="Title")
    if o.get("subtitle"):
        p = doc.add_paragraph(o["subtitle"])
        p.runs[0].font.size = Pt(13)
        p.runs[0].font.color.rgb = RGBColor(0x55, 0x60, 0x70) if color else RGBColor(0x40, 0x40, 0x40)
    p = doc.add_paragraph(f"Auteur : {o['author']}    |    Date : {o['date']}")
    p.runs[0].font.size = Pt(10)
    p.paragraph_format.space_after = Pt(10)
    doc.core_properties.title, doc.core_properties.author = o["title"], o["author"]

    def paragraphs(text):
        for block in [b.strip() for b in re.split(r"\n\s*\n", text or "") if b.strip()]:
            doc.add_paragraph(block.replace("\n", " "))

    if (o.get("intro") or "").strip():
        doc.add_heading("Introduction", level=1)
        paragraphs(o["intro"])

    # ----- pied de page : numéro -----
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("Page ")
    r.font.size = Pt(9)
    r2 = fp.add_run()
    r2.font.size = Pt(9)
    for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if t:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), t)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = txt
        r2._r.append(el)

    def caption(text, above=False):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.italic = True
        run.font.size = Pt(9.5)
        if above:
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(10)

    cur, nf, nt = None, 0, 0
    for it in items:
        if it["section"] != cur:
            cur = it["section"]
            doc.add_heading(cur, level=1)
        kind = it["kind"]
        if kind == "fig":
            nf += 1
            if it.get("png"):
                doc.add_picture(io.BytesIO(it["png"]), width=Cm(15.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                doc.paragraphs[-1].paragraph_format.keep_with_next = True
                caption(f"Figure {nf} : {it['title']}")
            else:
                caption(f"Figure {nf} : {it['title']} [graphique non exporté : bibliothèque kaleido indisponible]")
        elif kind == "table":
            nt += 1
            df = it["df"].copy()
            if not isinstance(df.index, pd.RangeIndex) or df.index.name:
                anonymous = df.index.name is None and not isinstance(df.index, pd.MultiIndex)
                df = df.reset_index()
                if anonymous:
                    df = df.rename(columns={"index": ""})
            df.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
            total = len(df)
            df = df.head(40)
            caption(f"Tableau {nt} : {it['title']}", above=True)
            nc = len(df.columns)
            size = Pt(9) if nc <= 6 else Pt(8) if nc <= 8 else Pt(7) if nc <= 10 else Pt(6.5)
            tb = doc.add_table(rows=1, cols=nc)
            tb.style = "Table Grid"
            tb.alignment = WD_TABLE_ALIGNMENT.CENTER
            widths = None
            if nc >= 5:      # première colonne (libellés) plus large, les autres se partagent le reste
                longest = max([len(_fmt_cell(v)) for v in df.iloc[:, 0]] + [4])
                w0 = min(max(0.19 * longest, 2.2), 4.5)
                widths = [Cm(w0)] + [Cm((16.6 - w0) / (nc - 1))] * (nc - 1)
                tb.autofit = False
                for j, w_ in enumerate(widths):
                    tb.columns[j].width = w_
                if nc > 10:   # marges de cellule réduites pour les tableaux très larges
                    mar = OxmlElement("w:tblCellMar")
                    for side in ("left", "right"):
                        e = OxmlElement(f"w:{side}")
                        e.set(qn("w:w"), "28")
                        e.set(qn("w:type"), "dxa")
                        mar.append(e)
                    look = tb._tbl.tblPr.find(qn("w:tblLook"))
                    (look.addprevious(mar) if look is not None else tb._tbl.tblPr.append(mar))
            hdr = tb.rows[0]
            hdr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            for j, c in enumerate(df.columns):
                cell = hdr.cells[j]
                if widths:
                    cell.width = widths[j]
                cell.text = ""
                run = cell.paragraphs[0].add_run(c)
                run.bold, run.font.size, run.font.color.rgb = True, size, HEAD_TXT
                shade(cell, HEAD_FILL)
            for i, (_, row) in enumerate(df.iterrows()):
                cells = tb.add_row().cells
                for j, v in enumerate(row):
                    if widths:
                        cells[j].width = widths[j]
                    txt = _fmt_cell(v)
                    cells[j].text = ""
                    par = cells[j].paragraphs[0]
                    run = par.add_run(txt)
                    run.font.size = size
                    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    if i % 2 == 1:
                        shade(cells[j], ZEBRA)
            if total > 40:
                p = doc.add_paragraph(f"Extrait : 40 premières lignes sur {total}.")
                p.runs[0].italic = True
                p.runs[0].font.size = Pt(8.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        elif kind == "text":
            tb = doc.add_table(rows=1, cols=1)
            tb.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tb.rows[0].cells[0]
            left_bar(cell, NOTE_BAR)      # tcBorders doit précéder shd dans le schéma
            shade(cell, NOTE_FILL)
            cell.text = ""
            pr = cell.paragraphs[0]
            rr = pr.add_run(it["title"])
            rr.bold, rr.font.color.rgb = True, ACC
            for para in it["paras"]:
                pp = cell.add_paragraph(para)
                pp.paragraph_format.space_after = Pt(3)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        else:   # conditions de validité
            p = doc.add_paragraph()
            run = p.add_run(it["title"])
            run.bold = True
            p.paragraph_format.keep_with_next = True
            for st_, txt in it["rows"]:
                bp = doc.add_paragraph(style="List Bullet")
                lab = bp.add_run(f"{STATUS_LABEL.get(st_, '')} : ")
                lab.bold = True
                bp.add_run(txt)

    if (o.get("conclusion") or "").strip():
        doc.add_heading("Conclusion", level=1)
        paragraphs(o["conclusion"])
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def page_rapport_word():
    page_title("Rapport Word", "Assembler les résultats de vos analyses et générer un document .docx", "fa-file-word")
    items = st.session_state.setdefault("report_items", [])
    if not items:
        callout("info", "Le rapport est vide. Sur chaque page d'analyse (Exploration, Liaisons, ACP, Régression, Sondages, Séries…), "
                        "ouvrez le bloc <b>« Ajouter cette analyse au rapport Word »</b> sous le titre de la page, puis cliquez sur "
                        "<b>Ajouter au rapport</b>. Revenez ensuite ici pour générer le document.")
        return
    vboxes([(len(items), "Éléments dans le rapport", "fa-layer-group", "blue"),
            (sum(i["kind"] == "fig" for i in items), "Graphiques", "fa-chart-column", "green"),
            (sum(i["kind"] == "table" for i in items), "Tableaux", "fa-table", "purple"),
            (sum(i["kind"] in ("text", "cond") for i in items), "Textes", "fa-align-left", "orange")])
    section("Contenu : ordre, titres et éléments à garder", "fa-list-ol")
    st.caption("Modifiez le numéro d'ordre pour déplacer un élément, décochez « Garder » pour l'exclure, et corrigez les titres si besoin.")
    tab = pd.DataFrame({"Ordre": range(1, len(items) + 1), "Garder": True, "Section": [i["section"] for i in items],
                        "Type": [KIND_LABEL[i["kind"]] for i in items], "Titre": [i["title"] for i in items]})
    ed = editor(tab, hide_index=True, key=f"report_editor_{len(items)}", disabled=["Section", "Type"],
                column_config={"Ordre": st.column_config.NumberColumn("Ordre", min_value=1, step=1),
                               "Garder": st.column_config.CheckboxColumn("Garder")})
    c1, c2 = st.columns(2)
    if c1.button("Retirer les éléments non gardés du rapport"):
        keep = [k for k, g in zip(range(len(items)), ed["Garder"]) if g]
        st.session_state.report_items = [items[k] for k in keep]
        notify("Éléments retirés.", "info")
        st.rerun()
    if c2.button("Vider tout le rapport"):
        st.session_state.report_items = []
        st.session_state.pop("docx_bytes", None)
        notify("Rapport vidé.", "info")
        st.rerun()

    section("Informations du document", "fa-heading")
    c1, c2 = st.columns(2)
    title = c1.text_input("Titre du rapport :", "Rapport d'analyse statistique")
    author = c2.text_input("Auteur :", st.session_state.get("user_name", ""))
    c1, c2 = st.columns(2)
    subtitle = c1.text_input("Sous-titre (cours, établissement…) :", "")
    date = c2.text_input("Date :", f"{datetime.now():%d/%m/%Y}")
    style = st.radio("Style :", ["Couleur (bleu, violet)", "Noir et blanc sobre"], horizontal=True)
    intro = st.text_area("Introduction (facultatif) :", "", height=90)
    conclusion = st.text_area("Conclusion (facultatif) :", "", height=90)

    if btn("Générer le document Word", ":material/description:", key="gen_docx"):
        order = ed.assign(_k=range(len(ed))).query("Garder").sort_values(["Ordre", "_k"], kind="stable")
        chosen = []
        for _, r in order.iterrows():
            it = dict(items[int(r["_k"])])
            it["title"] = str(r["Titre"]).strip() or it["title"]
            chosen.append(it)
        if not chosen:
            callout("fail", "Aucun élément gardé : cochez au moins un élément.")
        else:
            try:
                data = build_docx(chosen, {"title": title or "Rapport", "author": author or "Auteur", "subtitle": subtitle,
                                           "date": date, "style": style, "intro": intro, "conclusion": conclusion})
                st.session_state.docx_bytes = data
                st.session_state.docx_name = f"rapport_{datetime.now():%Y%m%d_%H%M%S}.docx"
                log_action(f"Génération du rapport Word : {len(chosen)} élément(s).")
            except ImportError:
                callout("fail", "La bibliothèque python-docx est absente : exécutez « pip install python-docx » (voir requirements.txt).")
            except Exception as e:
                callout("fail", f"Erreur lors de la génération du document : {e}")
    if st.session_state.get("docx_bytes"):
        callout("ok", "Document généré. Téléchargez-le ci-dessous (ouvrez-le avec Word ou LibreOffice).")
        btn("Télécharger le rapport Word", ":material/download:", kind="download", data=st.session_state.docx_bytes,
            file_name=st.session_state.docx_name,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


# =============================================================================
# RAPPORT PDF
# =============================================================================
def pdf_txt(s):
    return str(s).encode("latin-1", "replace").decode("latin-1")


class StatPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, pdf_txt("StatVision Pro - Rapport d'analyse statistique"), 0, 1, "C")
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", 0, 0, "C")


def pdf_bytes(pdf):
    try:
        out = pdf.output(dest="S")
    except TypeError:
        out = pdf.output()
    return out.encode("latin-1") if isinstance(out, str) else bytes(out)


def page_rapport():
    d = get_ctx()
    page_title("Rapport PDF", "Synthèse exportable de la session", "fa-file-pdf")
    inc_desc = st.checkbox("Inclure les statistiques descriptives des variables quantitatives", True)
    inc_log = st.checkbox("Inclure le journal des opérations de la session", True)
    if btn("Générer le rapport PDF", ":material/picture_as_pdf:"):
        try:
            pdf = StatPDF()
            pdf.set_auto_page_break(True, 15)
            pdf.add_page()
            pdf.set_font("Helvetica", "", 10)
            for line in [f"Auteur : {st.session_state.user_name} ({st.session_state.user_email})",
                         f"Base : {st.session_state.dataset_name}",
                         f"Observations : {d.df.shape[0]}  |  Variables : {d.df.shape[1]}",
                         f"Valeurs manquantes : {int(d.raw.isna().sum().sum())}",
                         f"Date de génération : {datetime.now():%Y-%m-%d %H:%M:%S}"]:
                pdf.cell(0, 7, pdf_txt(line), 0, 1)
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, "Types des variables", 0, 1)
            pdf.set_font("Helvetica", "", 9)
            for c in d.all:
                pdf.cell(0, 5.5, pdf_txt(f"- {c} : {d.roles[c]}"), 0, 1)
            if inc_desc and d.num:
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 11)
                pdf.cell(0, 8, pdf_txt("Statistiques descriptives (variables quantitatives)"), 0, 1)
                heads = ["Variable", "n", "Moyenne", "Ec.-type", "Min", "Médiane", "Max"]
                widths = [48, 15, 25, 25, 25, 25, 25]
                pdf.set_font("Helvetica", "B", 8)
                for h_, w_ in zip(heads, widths):
                    pdf.cell(w_, 6, pdf_txt(h_), 1, 0, "C")
                pdf.ln()
                pdf.set_font("Helvetica", "", 8)
                for c in d.num:
                    s = d.df[c].dropna()
                    if len(s) < 2:
                        continue
                    vals = [c[:24], len(s), f"{s.mean():.3f}", f"{s.std():.3f}", f"{s.min():.3f}", f"{s.median():.3f}", f"{s.max():.3f}"]
                    for x, w_ in zip(vals, widths):
                        pdf.cell(w_, 6, pdf_txt(x), 1, 0, "C")
                    pdf.ln()
            if inc_log and st.session_state.history_logs:
                pdf.ln(4)
                pdf.set_font("Helvetica", "B", 11)
                pdf.cell(0, 8, pdf_txt("Journal des opérations"), 0, 1)
                pdf.set_font("Helvetica", "", 8)
                for entry in reversed(st.session_state.history_logs[:80]):
                    pdf.multi_cell(0, 5, pdf_txt(entry))
            data = pdf_bytes(pdf)
            name = f"rapport_statvision_{datetime.now():%Y%m%d_%H%M%S}.pdf"
            st.session_state.pdf_history.append({"filename": name, "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "data": data})
            log_action(f"Génération du rapport PDF : {name}")
            callout("ok", "Rapport généré et ajouté à l'historique.")
            btn("Télécharger le rapport PDF", ":material/download:", kind="download", data=data, file_name=name, mime="application/pdf")
        except Exception as e:
            callout("fail", f"Erreur lors de la génération du PDF : {e}")


# =============================================================================
# HISTORIQUE
# =============================================================================
def page_historique():
    page_title("Historique", "Rapports générés et journal des opérations", "fa-clock-rotate-left")
    section("Rapports PDF de la session", "fa-file-pdf")
    if st.session_state.pdf_history:
        for i, it in enumerate(st.session_state.pdf_history):
            st.markdown(f"**{it['filename']}** — généré le {it['timestamp']}")
            btn("Télécharger", ":material/download:", kind="download", data=it["data"], file_name=it["filename"],
                mime="application/pdf", key=f"dl_pdf_{i}")
    else:
        callout("info", "Aucun rapport PDF généré pour le moment.")
    section("Journal des opérations", "fa-list-check")
    if st.session_state.history_logs:
        show_df(pd.DataFrame({"Opération": st.session_state.history_logs}), hide_index=True, capture=False)
    else:
        callout("info", "Aucune opération enregistrée.")


# =============================================================================
# COMPTES UTILISATEURS (PostgreSQL si DATABASE_URL, sinon SQLite local ; mots de passe hachés PBKDF2-SHA256 + sel)
# =============================================================================
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
DB_PATH = os.environ.get("STATVISION_DB", os.path.join(_HERE, "statvision_users.db"))
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PBKDF2_ROUNDS = 310_000
MAX_FAILS, LOCK_SECONDS = 5, 300


try:
    import psycopg2
    _INTEGRITY = (sqlite3.IntegrityError, psycopg2.IntegrityError)
except ImportError:                      # PostgreSQL facultatif
    psycopg2 = None
    _INTEGRITY = (sqlite3.IntegrityError,)


def _db_url():
    """Adresse PostgreSQL : secrets Streamlit (DATABASE_URL) ou variable d'environnement."""
    try:
        url = st.secrets["DATABASE_URL"]
    except Exception:
        url = None
    return url or os.environ.get("DATABASE_URL")


class _Db:
    """Connexion unifiée : PostgreSQL (comptes durables) si DATABASE_URL existe, sinon fichier SQLite local."""

    def __init__(self):
        url = _db_url()
        self.pg = bool(url)
        if self.pg:
            if psycopg2 is None:
                raise RuntimeError("psycopg2-binary n'est pas installé (voir requirements.txt).")
            self.con = psycopg2.connect(url, connect_timeout=10)
        else:
            self.con = sqlite3.connect(DB_PATH, timeout=10)
        blob, real = ("BYTEA", "DOUBLE PRECISION") if self.pg else ("BLOB", "REAL")
        self.execute(f"""CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY, name TEXT NOT NULL, salt {blob} NOT NULL, pwd_hash {blob} NOT NULL,
            created TEXT NOT NULL, failed INTEGER NOT NULL DEFAULT 0, locked_until {real} NOT NULL DEFAULT 0)""")
        self.con.commit()

    def execute(self, sql, params=()):
        cur = self.con.cursor()
        cur.execute(sql.replace("?", "%s") if self.pg else sql, params)
        return cur

    def commit(self):
        self.con.commit()

    def close(self):
        self.con.close()


def db():
    return _Db()


def hash_pwd(password, salt):
    return hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), salt, PBKDF2_ROUNDS)


def check_password_rules(pwd):
    if len(pwd or "") < 8:
        return "Le mot de passe doit comporter au moins 8 caractères."
    if not (re.search(r"[A-Za-z]", pwd) and re.search(r"\d", pwd)):
        return "Le mot de passe doit contenir au moins une lettre et un chiffre."
    return None


def create_account(name, email, pwd, pwd2):
    name, email = (name or "").strip(), (email or "").strip().lower()
    if len(name) < 2:
        return False, "Saisissez votre nom complet."
    if not EMAIL_RE.match(email):
        return False, "Adresse e-mail invalide."
    err = check_password_rules(pwd)
    if err:
        return False, err
    if pwd != pwd2:
        return False, "Les deux mots de passe ne correspondent pas."
    salt = os.urandom(16)
    try:
        with closing(db()) as con:
            con.execute("INSERT INTO users (email, name, salt, pwd_hash, created) VALUES (?,?,?,?,?)",
                        (email, name, salt, hash_pwd(pwd, salt), datetime.now().isoformat(timespec="seconds")))
            con.commit()
    except _INTEGRITY:
        return False, "Un compte existe déjà avec cette adresse e-mail."
    return True, name


def authenticate(email, pwd):
    email = (email or "").strip().lower()
    with closing(db()) as con:
        row = con.execute("SELECT name, salt, pwd_hash, failed, locked_until FROM users WHERE email=?", (email,)).fetchone()
        if row is None:
            hash_pwd(pwd, b"0" * 16)          # même durée de calcul : pas de fuite sur l'existence du compte
            return False, "E-mail ou mot de passe incorrect."
        name, salt, h, failed, locked = row
        salt, h = bytes(salt), bytes(h)
        if locked > time.time():
            return False, f"Compte verrouillé après plusieurs échecs. Réessayez dans {int((locked - time.time()) // 60) + 1} min."
        if hmac.compare_digest(hash_pwd(pwd, salt), h):
            con.execute("UPDATE users SET failed=0, locked_until=0 WHERE email=?", (email,))
            con.commit()
            return True, name
        failed += 1
        lock = time.time() + LOCK_SECONDS if failed >= MAX_FAILS else 0
        con.execute("UPDATE users SET failed=?, locked_until=? WHERE email=?", (0 if lock else failed, lock, email))
        con.commit()
        return False, "E-mail ou mot de passe incorrect."


def change_password(email, old, new, new2):
    ok, _ = authenticate(email, old)
    if not ok:
        return False, "Mot de passe actuel incorrect."
    err = check_password_rules(new)
    if err:
        return False, err
    if new != new2:
        return False, "Les deux nouveaux mots de passe ne correspondent pas."
    salt = os.urandom(16)
    with closing(db()) as con:
        con.execute("UPDATE users SET salt=?, pwd_hash=? WHERE email=?", (salt, hash_pwd(new, salt), email.strip().lower()))
        con.commit()
    return True, "Mot de passe modifié."


def delete_account(email, pwd):
    ok, _ = authenticate(email, pwd)
    if not ok:
        return False, "Mot de passe incorrect."
    with closing(db()) as con:
        con.execute("DELETE FROM users WHERE email=?", (email.strip().lower(),))
        con.commit()
    return True, "Compte supprimé."


def start_session(name, email):
    st.session_state.user_name = name
    st.session_state.user_email = email.strip().lower()
    st.session_state.authenticated = True
    log_action(f"Connexion de {name}.")


def safe_db(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        return False, f"Base des comptes indisponible ({type(e).__name__}). Réessayez ou contactez l'administrateur."


def login_screen():
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        html("""
        <div style="text-align:center;margin-top:44px">
        <div style="font-size:2.3rem;font-weight:700;color:#1f2d3d">STAT<span style="color:#7c3aed">VISION</span> PRO</div>
        <div style="color:#556070;margin-bottom:16px">Connectez-vous ou créez un compte pour commencer</div>
        </div>""")
        with st.container(border=True):
            t_in, t_new = st.tabs(["Connexion", "Créer un compte"])
            with t_in, guard():
                with st.form("login_form"):
                    em = st.text_input("Adresse e-mail :", key="li_email")
                    pw = st.text_input("Mot de passe :", type="password", key="li_pwd")
                    go_ = btn("Se connecter", ":material/login:", kind="submit")
                if go_:
                    ok, res = safe_db(authenticate, em, pw)
                    if ok:
                        start_session(res, em)
                        st.rerun()
                    callout("fail", res)
            with t_new, guard():
                with st.form("signup_form"):
                    nm = st.text_input("Nom complet :", key="su_name")
                    em2 = st.text_input("Adresse e-mail :", key="su_email")
                    p1 = st.text_input("Mot de passe (8 caractères minimum, lettres et chiffres) :", type="password", key="su_p1")
                    p2 = st.text_input("Confirmer le mot de passe :", type="password", key="su_p2")
                    go2 = btn("Créer mon compte", ":material/person_add:", kind="submit")
                if go2:
                    ok, res = safe_db(create_account, nm, em2, p1, p2)
                    if ok:
                        start_session(res, em2)
                        st.rerun()
                    callout("fail", res)
        st.caption("Les mots de passe sont stockés sous forme hachée (PBKDF2-SHA256 avec sel), jamais en clair." + (" Comptes enregistrés dans une base en ligne." if _db_url() else ""))


def page_compte():
    page_title("Mon compte", "Informations personnelles et sécurité", "fa-user-gear")
    callout("info", f"Nom : <b>{st.session_state.user_name}</b><br>E-mail : <b>{st.session_state.user_email}</b>")
    section("Changer le mot de passe", "fa-key")
    with st.form("pwd_form"):
        old = st.text_input("Mot de passe actuel :", type="password", key="cp_old")
        n1 = st.text_input("Nouveau mot de passe :", type="password", key="cp_new")
        n2 = st.text_input("Confirmer le nouveau mot de passe :", type="password", key="cp_new2")
        go_ = btn("Modifier le mot de passe", ":material/lock_reset:", kind="submit")
    if go_:
        ok, msg = safe_db(change_password, st.session_state.user_email, old, n1, n2)
        callout("ok" if ok else "fail", msg)
    section("Supprimer mon compte", "fa-user-xmark")
    with st.form("del_form"):
        callout("warn", "Suppression définitive du compte. Les données de la session en cours ne sont pas conservées.")
        pw = st.text_input("Mot de passe :", type="password", key="dl_pwd")
        sure = st.checkbox("Je confirme vouloir supprimer mon compte", key="dl_sure")
        go2 = btn("Supprimer mon compte", ":material/delete_forever:", kind="submit")
    if go2:
        if not sure:
            callout("fail", "Cochez la case de confirmation.")
        else:
            ok, msg = safe_db(delete_account, st.session_state.user_email, pw)
            if ok:
                st.session_state.clear()
                st.rerun()
            callout("fail", msg)


# =============================================================================
# APPLICATION
# =============================================================================
def build_navigation():
    P = lambda fn, **kw: st.Page(guarded(fn), **kw)
    return st.navigation({
        "": [P(page_accueil, title="Accueil", icon=":material/home:", url_path="accueil", default=True)],
        "Données": [
            P(page_donnees, title="Données", icon=":material/database:", url_path="donnees"),
            P(page_nettoyage, title="Nettoyage", icon=":material/cleaning_services:", url_path="nettoyage"),
            P(page_lignes_colonnes, title="Lignes & colonnes", icon=":material/table_rows:", url_path="lignes-colonnes")],
        "Statistique descriptive": [
            P(page_exploration, title="Exploration", icon=":material/search_insights:", url_path="exploration"),
            P(page_visualisations, title="Visualisations", icon=":material/bar_chart:", url_path="visualisations"),
            P(page_liaisons, title="Liaisons", icon=":material/link:", url_path="liaisons"),
            P(page_inference, title="Inférence", icon=":material/balance:", url_path="inference")],
        "Analyse multidimensionnelle": [
            P(page_acp, title="ACP", icon=":material/hub:", url_path="acp"),
            P(page_afc, title="AFC", icon=":material/grid_on:", url_path="afc"),
            P(page_classification, title="Classification", icon=":material/account_tree:", url_path="classification"),
            P(page_regression, title="Régression", icon=":material/trending_up:", url_path="regression")],
        "Sondages & séries": [
            P(page_sondages, title="Sondages", icon=":material/casino:", url_path="sondages"),
            P(page_series, title="Séries temporelles", icon=":material/timeline:", url_path="series")],
        "Sortie": [
            P(page_rapport_word, title="Rapport Word", icon=":material/description:", url_path="rapport-word"),
            P(page_rapport, title="Rapport PDF", icon=":material/picture_as_pdf:", url_path="rapport"),
            P(page_historique, title="Historique", icon=":material/history:", url_path="historique"),
            *([] if os.environ.get("STATVISION_LOCAL") == "1" else
              [P(page_compte, title="Mon compte", icon=":material/manage_accounts:", url_path="compte")])],
    })


def main():
    init_state()
    if os.environ.get("STATVISION_LOCAL") == "1" and not st.session_state.authenticated:
        start_session("Utilisateur local", "local@localhost")      # mode local : sans compte
    if not st.session_state.authenticated:
        login_screen()
        st.stop()
    with st.sidebar:
        html(f"""
        <div class="brand"><div class="logo"><i class="fa-solid fa-chart-line"></i></div>
        <div><div class="n">StatVision Pro</div><div class="s">Analyse statistique</div></div></div>
        <div class="userbox"><i class="fa-solid fa-user"></i>{st.session_state.user_name}</div>""")
    nav = build_navigation()
    with st.sidebar:
        st.markdown("---")
        if os.environ.get("STATVISION_LOCAL") != "1" and btn("Déconnexion", ":material/logout:", key="logout"):
            st.session_state.clear()
            st.rerun()
    flash = st.session_state.pop("flash", None)
    if flash:
        callout(*flash)
    nav.run()


main()
