#!/usr/bin/env python3
"""
app_paint_decision_engine.py
============================
Decorative-Paint SLA & Fulfillment Decision Engine (Streamlit dashboard).

Reads the artifacts written by `train_paint_dml.py` (paint_dml_artifacts.pkl) plus the order history CSV
and shows, for any order:
  Tab 1  order simulator   - counterfactual delay under all four fulfillment bundles
  Tab 2  segment explorer  - CATE curves with 95% bands and segment heat maps
  Tab 3  benchmarks, rules - naive vs DML-IRM, policy value, if-then policy tree rules
  Tab 4  robustness test   - live random-confounder (placebo) refutation

Run:  streamlit run app_paint_decision_engine.py
(keep this file next to train_paint_dml.py; it re-uses its estimators for the live refutation test)
"""
from __future__ import annotations

import html
import inspect
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Paint SLA & Fulfillment Decision Engine", page_icon="\U0001F3A8",
                   layout="wide", initial_sidebar_state="expanded")

try:
    import train_paint_dml as tpd
except ImportError:  # pragma: no cover
    st.error("`train_paint_dml.py` must sit in the same folder as this app (it provides the estimators).")
    st.stop()

# --------------------------------------------------------------------------------------
# Design tokens
# --------------------------------------------------------------------------------------
INK, LAPIS, TURMERIC = "#16193A", "#2D4DA8", "#D98E04"
JADE, VERMILION, SLATE, MIST, LINE = "#1F8A70", "#C8412B", "#5B6479", "#F1F3F8", "#D9DEE8"
T_COLORS = {"D1": LAPIS, "D2": TURMERIC}
T_SHORT = {"D1": "Priority dispatch", "D2": "Pre-tinted stock"}
POLICY_SHORT = ["Standard", "Priority dispatch", "Pre-tinted stock", "Priority + pre-tinted"]
POLICY_FULL = ["Standard (0,0)", "Priority dispatch (1,0)", "Pre-tinted stock (0,1)", "Priority + pre-tinted (1,1)"]
POLICY_COLORS = ["#9AA3B8", LAPIS, TURMERIC, "#6B3FA0"]
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
FONT = "Public Sans, Segoe UI, Helvetica Neue, Arial, sans-serif"

DEFAULT_DATA = os.environ.get("PAINT_DATA", "indian_paint_supply_chain_dml.csv")
DEFAULT_ARTIFACTS = os.environ.get("PAINT_ARTIFACTS", "paint_dml_artifacts.pkl")
HERE = Path(__file__).resolve().parent

PRESETS = {
    "Pre-Festive Metro Emulsion Rush": dict(
        city_tier="Metro", region_zone="West", product_segment="Interior_Emulsion",
        season_regime="Pre_Festive_Peak", order_month=10, day_of_week=0, dealer_order_volume_l=1200,
        depot_stock_cover_days=4.0, dealer_credit_days=30, route_distance_km=40, competitive_intensity_idx=0.80),
    "Long-Haul Rural Waterproofing": dict(
        city_tier="Tier_3_Rural", region_zone="East", product_segment="Waterproofing_Specialty",
        season_regime="Peak_Construction", order_month=4, day_of_week=3, dealer_order_volume_l=450,
        depot_stock_cover_days=7.0, dealer_credit_days=45, route_distance_km=950, competitive_intensity_idx=0.35),
    "Monsoon Tier-2 Bulk Order": dict(
        city_tier="Tier_2", region_zone="South", product_segment="Economy_Distemper_Primer",
        season_regime="Monsoon_Slowdown", order_month=7, day_of_week=2, dealer_order_volume_l=2500,
        depot_stock_cover_days=9.0, dealer_credit_days=60, route_distance_km=320, competitive_intensity_idx=0.55),
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Public+Sans:wght@400;500;600&display=swap');
html, body, .stApp {{ font-family: {FONT}; color: {INK}; }}
.stApp {{ background: #F7F8FB; }}
.block-container {{ padding-top: 3.4rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ font-family: 'Bricolage Grotesque', {FONT}; color: {INK}; letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ background: #ECEFF6; border-right: 1px solid {LINE}; }}
.app-hero {{ background: {INK}; color: #fff; border-radius: 16px; padding: 26px 30px 22px 30px; margin-bottom: 18px; }}
.app-hero .t {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 2.05rem; line-height: 1.1; }}
.app-hero .s {{ color: #C4CAE0; margin-top: 8px; font-size: 1.0rem; max-width: 760px; }}
.pill-row {{ margin-top: 16px; display: flex; flex-wrap: wrap; gap: 8px; }}
.pill {{ background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.22); color: #fff;
         border-radius: 999px; padding: 4px 13px; font-size: .84rem; font-weight: 500; }}
.pill.hl {{ background: {TURMERIC}; border-color: {TURMERIC}; color: {INK}; font-weight: 600; }}
.rec {{ background: #fff; border: 1px solid {LINE}; border-left: 10px solid var(--c); border-radius: 12px;
        padding: 18px 22px; margin-bottom: 14px; display: flex; flex-wrap: wrap; align-items: center;
        justify-content: space-between; gap: 14px; }}
.rec .k {{ color: {SLATE}; font-size: .9rem; }}
.rec .v {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 1.75rem; line-height: 1.15; }}
.rec .acts {{ display: flex; flex-direction: column; gap: 6px; align-items: flex-end; }}
.kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 14px 18px; height: 100%; }}
.kpi .k {{ color: {SLATE}; font-size: .88rem; }}
.kpi .v {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 2.0rem; line-height: 1.2; }}
.kpi .n {{ color: {SLATE}; font-size: .85rem; margin-top: 2px; }}
.badge {{ display: inline-block; border-radius: 6px; padding: 2px 9px; font-size: .8rem; font-weight: 600; }}
.b-ok {{ background: #DDF1EA; color: #0F5F4B; }}
.b-risk {{ background: #F8DFD9; color: #8E2A18; }}
.b-info {{ background: #DFE6F8; color: #203C86; }}
.b-warn {{ background: #FBEBC8; color: #7A4B00; }}
.b-mute {{ background: #E8EBF2; color: {SLATE}; }}
.pm {{ display: grid; grid-template-columns: 86px 1fr 1fr; gap: 10px; align-items: stretch; }}
.pm .h {{ color: {SLATE}; font-size: .82rem; display: flex; align-items: flex-end; padding-bottom: 2px; }}
.pm .rh {{ color: {SLATE}; font-size: .82rem; display: flex; align-items: center; }}
.chip {{ background: #fff; border: 1px solid {LINE}; border-radius: 10px 10px 6px 6px; overflow: hidden;
         transition: transform .15s ease; }}
.chip .sw {{ height: 44px; background: var(--c); }}
.chip .bd {{ padding: 9px 12px 11px 12px; }}
.chip .nm {{ font-size: .86rem; font-weight: 600; }}
.chip .hr {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 1.6rem; line-height: 1.2; }}
.chip .sv {{ font-size: .82rem; color: {SLATE}; margin-top: 2px; }}
.chip.best {{ transform: translateY(-5px); border-color: {TURMERIC}; box-shadow: 0 0 0 2px {TURMERIC}; }}
.chip.base {{ border-style: dashed; border-color: {SLATE}; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 14px 18px; height: 100%; }}
.card h4 {{ margin: 0 0 8px 0; font-size: 1.02rem; }}
.card table {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
.card td, .card th {{ padding: 5px 4px; border-bottom: 1px solid #EEF0F5; text-align: left; }}
.card th {{ color: {SLATE}; font-weight: 500; font-size: .82rem; }}
.card td.r, .card th.r {{ text-align: right; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 14px 0; }}
.ci {{ background: #fff; border: 1px solid {LINE}; border-radius: 8px; padding: 3px 10px; font-size: .84rem; }}
.ci b {{ font-weight: 600; }}
.rule {{ background: #fff; border: 1px solid {LINE}; border-left: 6px solid var(--c); border-radius: 10px;
         padding: 12px 16px; margin-bottom: 10px; }}
.rule .top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }}
.rule .if {{ font-size: .93rem; line-height: 1.45; }}
.rule .if i {{ color: {SLATE}; font-style: normal; font-weight: 600; }}
.rule .m {{ margin-top: 8px; font-size: .88rem; color: {SLATE}; }}
.rule .m b {{ color: {INK}; font-size: 1.05rem; }}
div[data-baseweb="tab-list"] {{ gap: 6px; }}
button[data-baseweb="tab"] {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 700; font-size: 1.0rem; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _supports(fn, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover
        return False


STRETCH_BTN = {"width": "stretch"} if _supports(st.button, "width") else {"use_container_width": True}
STRETCH_PLOT = {"width": "stretch"} if _supports(st.plotly_chart, "width") else {"use_container_width": True}
STRETCH_DF = {"width": "stretch"} if _supports(st.dataframe, "width") else {"use_container_width": True}


def show_fig(fig: go.Figure, key: str | None = None) -> None:
    fig.update_layout(template="plotly_white", font=dict(family=FONT, size=13, color=INK),
                      margin=dict(l=10, r=10, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, key=key, **STRETCH_PLOT)


def show_df(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, **STRETCH_DF, **kw)


def esc(x) -> str:
    return html.escape(str(x))


def nice(s: str) -> str:
    return str(s).replace("_", " ")


def H(v: float, signed: bool = False, digits: int = 1) -> str:
    s = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return s.replace("-", "\u2212") + " h"


def ci_txt(v: float, lo: float, hi: float, digits: int = 1) -> str:
    f = lambda z: f"{z:.{digits}f}".replace("-", "\u2212")  # noqa: E731
    return f"{f(v)} h  [{f(lo)}, {f(hi)}]"


def badge(text: str, kind: str) -> str:
    return f'<span class="badge b-{kind}">{esc(text)}</span>'


def sla_badge(v: float, sla: float) -> str:
    return badge("On-time", "ok") if v <= sla else badge("SLA risk", "risk")


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    if p.exists():
        return p
    return HERE / p if (HERE / p).exists() else p


@st.cache_resource(show_spinner="Loading causal model artifacts ...")
def load_artifacts(path: str, mtime: float):
    import pickle
    with open(path, "rb") as fh:
        return pickle.load(fh)


@st.cache_data(show_spinner="Loading order history ...")
def load_orders(path: str, mtime: float) -> pd.DataFrame:
    return tpd.load_data(path)


# --------------------------------------------------------------------------------------
# Sidebar part 1: file locations (rendered at the bottom of the sidebar, evaluated first)
# --------------------------------------------------------------------------------------
sb_top = st.sidebar.container()
sb_bottom = st.sidebar.container()
with sb_bottom:
    with st.expander("Data and model files"):
        art_path = st.text_input("Artifacts (.pkl)", DEFAULT_ARTIFACTS)
        data_path = st.text_input("Order history (.csv)", DEFAULT_DATA)

art_file, data_file = resolve(art_path), resolve(data_path)
missing = [f"`{p}`" for p in (art_file, data_file) if not p.exists()]
if missing:
    st.error(f"Missing file(s): {', '.join(missing)}. Run `python train_paint_dml.py` first "
             "(it needs the CSV), then reload this page.")
    st.stop()

art = load_artifacts(str(art_file), art_file.stat().st_mtime)
df = load_orders(str(data_file), data_file.stat().st_mtime)
meta = art["meta"]
NUM_META, CAT_LEVELS = meta["num_meta"], meta["cat_levels"]
ATE = art["DML_IRM_ATE"].set_index("Treatment")
POL = art["policy"]
OUT_Q = meta["outcome_quantiles"]


# --------------------------------------------------------------------------------------
# Session state, presets, order controls
# --------------------------------------------------------------------------------------
def coerce(col: str, v):
    nm = NUM_META[col]
    v = min(max(float(v), nm["min"]), nm["max"])
    return int(round(v)) if nm["is_int"] else float(round(v, 3))


def apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = coerce(k, v) if k in NUM_META else v


def apply_preset_from_tab() -> None:
    apply_preset(st.session_state["tab_preset"])


def num_slider(col: str, label: str, step: float | None = None) -> None:
    """Slider bound to st.session_state['in_<col>'], robust to constant columns."""
    nm = NUM_META[col]
    lo, hi = nm["min"], nm["max"]
    if hi <= lo:
        hi = lo + 1.0
    if nm["is_int"]:
        st.slider(label, int(lo), int(np.ceil(hi)), key=f"in_{col}")
    else:
        st.slider(label, float(lo), float(hi), step=step or max(round((hi - lo) / 200, 3), 0.001), key=f"in_{col}")


if "initialised" not in st.session_state:
    apply_preset("Pre-Festive Metro Emulsion Rush")
    st.session_state["initialised"] = True
    st.session_state["sla_hours"] = float(round(OUT_Q["p60"]))
    st.session_state["baseline_idx"] = 0

with sb_top:
    st.markdown("### Order scenario")
    st.caption("Load a preset, then fine-tune any input.")
    for i, name in enumerate(PRESETS):
        st.button(name, key=f"preset_btn_{i}", on_click=apply_preset, args=(name,), **STRETCH_BTN)

    with st.expander("Market and route", expanded=True):
        st.selectbox("City tier", CAT_LEVELS["city_tier"], key="in_city_tier", format_func=nice)
        st.selectbox("Region zone", CAT_LEVELS["region_zone"], key="in_region_zone")
        num_slider("route_distance_km", "Route distance (km)")
        num_slider("competitive_intensity_idx", "Competitive intensity index")
    with st.expander("Product and season", expanded=True):
        st.selectbox("Product segment", CAT_LEVELS["product_segment"], key="in_product_segment", format_func=nice)
        st.selectbox("Season regime", CAT_LEVELS["season_regime"], key="in_season_regime", format_func=nice)
        st.slider("Order month", 1, 12, key="in_order_month")
        st.selectbox("Day of week", list(range(7)), key="in_day_of_week", format_func=lambda i: DOW[i])
    with st.expander("Volume, stock and credit", expanded=True):
        num_slider("dealer_order_volume_l", "Dealer order volume (litres)")
        num_slider("depot_stock_cover_days", "Depot stock cover (days)", step=0.1)
        num_slider("dealer_credit_days", "Dealer credit (days)")

    st.markdown("### Service target")
    st.slider("SLA target (hours of delay)", float(np.floor(OUT_Q["p5"])), float(np.ceil(OUT_Q["p95"])) + 1.0,
              step=1.0, key="sla_hours")
    st.selectbox("Current fulfillment policy", list(range(4)), key="baseline_idx",
                 format_func=lambda i: POLICY_FULL[i])

ORDER = {c: st.session_state[f"in_{c}"] for c in tpd.CONFOUNDERS}
SLA = float(st.session_state["sla_hours"])
BASE = int(st.session_state["baseline_idx"])

# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
pills = [f"{meta['n_rows']:,} orders", f"{meta['n_confounders']} confounders", "DML-IRM",
         f"{meta['n_folds']}-fold cross-fitting", meta["learner"]]
st.markdown(
    '<div class="app-hero"><div class="t">Decorative-Paint SLA &amp; Fulfillment Decision Engine</div>'
    '<div class="s">Which fulfillment bundle gets this order to the dealer fastest? Answers come from causal '
    'estimates that adjust for market, product, season, inventory, credit and route.</div>'
    '<div class="pill-row">' + "".join(f'<span class="pill{" hl" if i == 2 else ""}">{esc(p)}</span>'
                                       for i, p in enumerate(pills)) + '</div></div>',
    unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Order simulator", "Segment explorer", "Benchmarks and rules", "Robustness test"])

# ======================================================================================
# TAB 1 - Counterfactual simulator
# ======================================================================================
with tab1:
    Xrow = art["preprocessor"].transform(pd.DataFrame([ORDER])[tpd.CONFOUNDERS])
    mu = np.array([float(m.predict(Xrow)[0]) for m in POL["final_models"]])
    opt = int(mu.argmin())
    if mu[BASE] - mu[opt] < 0.05:      # treat tiny gaps as a tie: keep the current policy
        opt = BASE
    saved = float(mu[BASE] - mu[opt])
    pct = saved / mu[BASE] * 100 if mu[BASE] > 0 else 0.0

    # Order summary + preset loader
    chip_labels = {"dealer_order_volume_l": "order volume (L)", "depot_stock_cover_days": "stock cover (days)",
                   "dealer_credit_days": "credit (days)", "route_distance_km": "distance (km)",
                   "competitive_intensity_idx": "competition index"}
    chips = "".join(f'<span class="ci">{esc(chip_labels.get(k, nice(k)))}: '
                    f'<b>{esc(DOW[v] if k == "day_of_week" else (f"{v:,}" if isinstance(v, int) else nice(v)))}</b></span>'
                    for k, v in ORDER.items())
    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
    c_a, c_b, _ = st.columns([2, 1, 3])
    c_a.selectbox("Load a preset scenario", list(PRESETS), key="tab_preset", label_visibility="collapsed")
    c_b.button("Load preset", key="tab_preset_btn", on_click=apply_preset_from_tab, **STRETCH_BTN)

    # Hero recommendation
    def action_text(lever: str, now: int, want: int) -> str:
        if want == now:
            return f"Keep {lever} {'on' if want else 'off'}"
        return f"Switch {lever} {'on' if want else 'off'}"

    d1_now, d2_now = POL["policies"][BASE]
    d1_opt, d2_opt = POL["policies"][opt]
    kind = lambda now, want: "info" if now != want else "mute"  # noqa: E731
    if opt == BASE and BASE == 0:
        headline = "Standard fulfillment is already the fastest option"
    else:
        headline = POLICY_SHORT[opt] if opt != BASE else f"Stay with {POLICY_SHORT[opt].lower()}"
    st.markdown(
        f'<div class="rec" style="--c:{POLICY_COLORS[opt]}"><div><div class="k">Recommended fulfillment bundle</div>'
        f'<div class="v">{esc(headline)}</div></div><div class="acts">'
        f'{badge(action_text("priority dispatch", d1_now, d1_opt), kind(d1_now, d1_opt))}'
        f'{badge(action_text("pre-tinted stock", d2_now, d2_opt), kind(d2_now, d2_opt))}</div></div>',
        unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    k1.markdown(f'<div class="kpi"><div class="k">Baseline delay ({esc(POLICY_SHORT[BASE].lower())})</div>'
                f'<div class="v">{mu[BASE]:.1f} h</div><div class="n">{sla_badge(mu[BASE], SLA)} '
                f'&nbsp;SLA target {SLA:.0f} h</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi"><div class="k">Delay with recommended bundle</div>'
                f'<div class="v" style="color:{JADE if mu[opt] <= SLA else VERMILION}">{mu[opt]:.1f} h</div>'
                f'<div class="n">{sla_badge(mu[opt], SLA)} &nbsp;{esc(POLICY_SHORT[opt])}</div></div>',
                unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi"><div class="k">SLA hours saved on this order</div>'
                f'<div class="v" style="color:{JADE if saved > 0 else SLATE}">{saved:.1f} h</div>'
                f'<div class="n">{pct:.0f}% faster than baseline</div></div>', unsafe_allow_html=True)
    st.write("")

    # Chart + policy matrix
    col_chart, col_matrix = st.columns([1.15, 1])
    with col_chart:
        fig = make_subplots(rows=1, cols=2, column_widths=[0.56, 0.44], horizontal_spacing=0.12,
                            subplot_titles=("Predicted delay (hours)", "Hours saved vs baseline"))
        outline = [3 if i == opt else 0 for i in range(4)]
        fig.add_trace(go.Bar(x=POLICY_SHORT, y=mu, marker=dict(color=POLICY_COLORS,
                                                                line=dict(color=INK, width=outline)),
                             text=[f"{v:.1f}" for v in mu], textposition="outside", showlegend=False,
                             hovertemplate="%{x}<br>%{y:.1f} h<extra></extra>"), row=1, col=1)
        fig.add_hline(y=SLA, line_dash="dash", line_color=VERMILION, row=1, col=1,
                      annotation_text=f"SLA {SLA:.0f} h", annotation_position="top right",
                      annotation_font_color=VERMILION)
        gain = mu[BASE] - mu
        fig.add_trace(go.Bar(x=POLICY_SHORT, y=gain,
                             marker_color=[JADE if g > 0.05 else (VERMILION if g < -0.05 else "#B9C0D0") for g in gain],
                             text=[f"{g:+.1f}".replace("-", "\u2212") for g in gain], textposition="outside",
                             showlegend=False, hovertemplate="%{x}<br>%{y:+.1f} h<extra></extra>"), row=1, col=2)
        fig.update_yaxes(range=[0, max(mu.max(), SLA) * 1.25], row=1, col=1)
        pad = max(abs(gain).max(), 1) * 0.35
        fig.update_yaxes(range=[min(gain.min(), 0) - pad, max(gain.max(), 0) + pad], row=1, col=2)
        fig.update_xaxes(tickangle=-30, tickfont=dict(size=11))
        fig.update_layout(height=380)
        show_fig(fig, key="t1_bars")
    with col_matrix:
        st.markdown("**Policy matrix**")
        cells = {}
        for k, (a, b) in enumerate(POL["policies"]):
            cls = ("best " if k == opt else "") + ("base" if k == BASE else "")
            diff = mu[BASE] - mu[k]
            note = ("Current policy" if k == BASE else
                    (f"Saves {diff:.1f} h vs baseline" if diff > 0.05 else
                     (f"{abs(diff):.1f} h slower than baseline" if diff < -0.05 else "Same as baseline")))
            tag = (badge("Recommended", "warn") + " " if k == opt else "")
            cells[(a, b)] = (f'<div class="chip {cls}" style="--c:{POLICY_COLORS[k]}"><div class="sw"></div>'
                             f'<div class="bd"><div class="nm">{esc(POLICY_SHORT[k])}</div>'
                             f'<div class="hr">{mu[k]:.1f} h</div><div>{tag}{sla_badge(mu[k], SLA)}</div>'
                             f'<div class="sv">{note}</div></div></div>')
        st.markdown(
            '<div class="pm"><div></div><div class="h">Pre-tinted stock off</div><div class="h">Pre-tinted stock on</div>'
            f'<div class="rh">Priority dispatch off</div>{cells[(0, 0)]}{cells[(0, 1)]}'
            f'<div class="rh">Priority dispatch on</div>{cells[(1, 0)]}{cells[(1, 1)]}</div>',
            unsafe_allow_html=True)
        rm = np.mean(POL["oof_rmse"])
        st.caption(f"Order-level predictions typically differ from actual delays by about \u00b1{rm:.1f} h "
                   "(out-of-fold RMSE), so read gaps smaller than that as ties. Formal confidence intervals for the "
                   "average effects are in the proof strip below.")

    # Proof strip
    st.markdown("#### Triangulated evidence")
    p1, p2, p3 = st.columns(3)
    rows = "".join(
        f'<tr><td>{esc(T_SHORT[k])}</td><td class="r" style="white-space:nowrap"><b>{ATE.loc[k, "DML_IRM_ATE_Hrs"]:+.2f}</b> h</td>'
        f'<td class="r">[{ATE.loc[k, "CI_95_Low"]:.2f}, {ATE.loc[k, "CI_95_High"]:.2f}]</td>'
        f'<td class="r">{ATE.loc[k, "Naive_Diff_Hrs"]:+.2f}</td></tr>'.replace("-", "\u2212") for k in ("D1", "D2"))
    p1.markdown(f'<div class="card"><h4>Population effect (DML-IRM)</h4><table><tr><th>Lever</th>'
                f'<th class="r">ATE</th><th class="r">95% CI</th><th class="r">Naive</th></tr>{rows}</table>'
                f'<div style="color:{SLATE};font-size:.82rem;margin-top:8px">Average change in delay across all '
                f'{meta["n_rows"]:,} orders. Negative means faster.</div></div>', unsafe_allow_html=True)

    with p2:
        sl = df[(df["product_segment"] == ORDER["product_segment"]) & (df["season_regime"] == ORDER["season_regime"])]
        g = (sl.groupby([tpd.TREATMENTS["D1"], tpd.TREATMENTS["D2"]])[tpd.OUTCOME].agg(["mean", "size"]))
        rows = ""
        for k, (a, b) in enumerate(POL["policies"]):
            if (a, b) in g.index:
                r = g.loc[(a, b)]
                rows += (f'<tr><td>{esc(POLICY_SHORT[k])}</td><td class="r"><b>{r["mean"]:.1f}</b> h</td>'
                         f'<td class="r">{int(r["size"]):,}</td></tr>')
            else:
                rows += f'<tr><td>{esc(POLICY_SHORT[k])}</td><td class="r">n/a</td><td class="r">0</td></tr>'
        p2.markdown(f'<div class="card"><h4>History: {esc(nice(ORDER["product_segment"]))} in '
                    f'{esc(nice(ORDER["season_regime"]))}</h4><table><tr><th>Policy</th><th class="r">Raw mean delay</th>'
                    f'<th class="r">Orders</th></tr>{rows}</table><div style="color:{SLATE};font-size:.82rem;'
                    f'margin-top:8px">{len(sl):,} matching orders. Raw averages are not adjusted for who got '
                    f'which lever.</div></div>', unsafe_allow_html=True)

    cc = art["cate_curves"]
    def interp(key: str, feat: str, val: float):
        sm = cc[key][feat]["smooth"]
        x = sm["x"].to_numpy()
        out = tuple(float(np.interp(val, x, sm[c].to_numpy())) for c in ("cate", "ci_low", "ci_high"))
        return out, bool(val < x.min() or val > x.max())
    rows, flag = "", False
    for key in ("D1", "D2"):
        cells_txt = []
        for feat in ("route_distance_km", "dealer_order_volume_l"):
            (c, lo, hi), out_of_range = interp(key, feat, float(ORDER[feat]))
            flag = flag or out_of_range
            cells_txt.append(f'<b>{c:+.1f}</b> h <span style="color:{SLATE}">[{lo:.1f}, {hi:.1f}]</span>'
                             .replace("-", "\u2212") + ("*" if out_of_range else ""))
        rows += f'<tr><td>{esc(T_SHORT[key])}</td><td class="r">{cells_txt[0]}</td><td class="r">{cells_txt[1]}</td></tr>'
    p3.markdown(f'<div class="card"><h4>Effect at this order\u2019s size and distance</h4><table><tr><th>Lever</th>'
                f'<th class="r">At {ORDER["route_distance_km"]:,.0f} km</th>'
                f'<th class="r">At {ORDER["dealer_order_volume_l"]:,.0f} L</th></tr>{rows}</table>'
                f'<div style="color:{SLATE};font-size:.82rem;margin-top:8px">Interpolated CATE with 95% band.'
                f'{" * Outside the plotted range, edge value used." if flag else ""}</div></div>',
                unsafe_allow_html=True)

# ======================================================================================
# TAB 2 - Heterogeneity explorer
# ======================================================================================
with tab2:
    st.markdown("#### How the effect changes along each driver")
    c1, c2, c3 = st.columns([2, 2, 1])
    feat_labels = {"route_distance_km": "Route distance (km)", "dealer_order_volume_l": "Order volume (L)",
                   "depot_stock_cover_days": "Stock cover (days)"}
    feat = c1.radio("Driver", tpd.CATE_FEATURES, horizontal=True, format_func=feat_labels.get, key="cate_feat")
    treats = c2.multiselect("Levers", ["D1", "D2"], default=["D1", "D2"], format_func=lambda k: T_SHORT[k],
                            key="cate_treats")
    show_bins = c3.checkbox("Show binned averages", value=True, key="cate_bins")

    fig = go.Figure()
    for key in treats:
        sm, bn, col = cc[key][feat]["smooth"], cc[key][feat]["bins"], T_COLORS[key]
        fig.add_trace(go.Scatter(x=np.r_[sm["x"], sm["x"][::-1]], y=np.r_[sm["ci_high"], sm["ci_low"][::-1]],
                                 fill="toself", fillcolor=rgba(col, 0.16), line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=sm["x"], y=sm["cate"], mode="lines", name=T_SHORT[key],
                                 line=dict(color=col, width=3),
                                 hovertemplate=f"{nice(feat)} %{{x:,.1f}}<br>effect %{{y:+.2f}} h<extra>{T_SHORT[key]}</extra>"))
        if show_bins:
            fig.add_trace(go.Scatter(x=bn["x"], y=bn["cate"], mode="markers", name=f"{T_SHORT[key]} (bins)",
                                     marker=dict(color=col, size=7, symbol="circle-open", line=dict(width=1.5)),
                                     error_y=dict(type="data", array=(bn["ci_high"] - bn["cate"]).to_numpy(),
                                                  color=rgba(col, 0.5), thickness=1, width=2),
                                     hovertemplate=f"bin mean %{{x:,.1f}}<br>%{{y:+.2f}} h<extra>{T_SHORT[key]}</extra>"))
    fig.add_hline(y=0, line_dash="dot", line_color=SLATE)
    cur = float(ORDER[feat])
    fig.add_vline(x=cur, line_dash="dash", line_color=INK, annotation_text="current order",
                  annotation_position="top")
    fig.update_layout(height=450, xaxis_title=feat_labels[feat], yaxis_title="Effect on delay (hours)",
                      legend=dict(orientation="h", y=1.16, x=0), margin=dict(l=10, r=10, t=90, b=10), title=None)
    show_fig(fig, key="cate_curve")
    st.caption("Below the zero line, the lever shortens delivery. The shaded ribbon is the 95% confidence band.")

    st.markdown("#### Where each lever pays off")
    seg = art["segment_cate"]
    seg_levels = [lv for lv in CAT_LEVELS["product_segment"]]
    sea_levels = [lv for lv in CAT_LEVELS["season_regime"]]
    mats = {}
    for key in ("D1", "D2"):
        cr = seg[key]["cross"].set_index(["product_segment", "season_regime"])
        mats[key] = -np.array([[cr["cate"].get((s, e), np.nan) for e in sea_levels] for s in seg_levels])
    zabs = float(np.nanmax(np.abs(np.concatenate([m.ravel() for m in mats.values()])))) or 1.0
    fig = make_subplots(rows=1, cols=2, subplot_titles=[T_SHORT["D1"], T_SHORT["D2"]], horizontal_spacing=0.06,
                        shared_yaxes=True)
    for j, key in enumerate(("D1", "D2"), start=1):
        fig.add_trace(go.Heatmap(z=mats[key], x=[nice(s) for s in sea_levels], y=[nice(s) for s in seg_levels],
                                 text=[[f"{v:.1f}" for v in r] for r in mats[key]], texttemplate="%{text}",
                                 colorscale=[[0, VERMILION], [0.5, "#F4F5F9"], [1, JADE]], zmin=-zabs, zmax=zabs,
                                 showscale=(j == 2), colorbar=dict(title="Hours saved", thickness=12),
                                 hovertemplate="%{y}<br>%{x}<br>%{z:.1f} h saved<extra></extra>"), row=1, col=j)
    fig.update_layout(height=360)
    show_fig(fig, key="cate_heat")
    st.caption("Hours saved per order by product segment and season (green = faster delivery, red = adverse effect).")

    tier_fig = go.Figure()
    for key in ("D1", "D2"):
        s = seg[key]["single"]
        s = s[s["dimension"] == "city_tier"].set_index("level").reindex(CAT_LEVELS["city_tier"]).reset_index()
        tier_fig.add_trace(go.Bar(y=[nice(x) for x in s["level"]], x=-s["cate"], orientation="h", name=T_SHORT[key],
                                  marker_color=T_COLORS[key],
                                  error_x=dict(type="data", array=((s["ci_high"] - s["ci_low"]) / 2).to_numpy(),
                                               color=INK, thickness=1.2, width=4),
                                  hovertemplate="%{y}<br>%{x:.1f} h saved<extra>" + T_SHORT[key] + "</extra>"))
    tier_fig.add_vline(x=0, line_color=SLATE)
    tier_fig.update_layout(height=300, barmode="group", xaxis_title="Hours saved per order (95% CI)",
                           yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.15, x=0),
                           title=dict(text="By city tier", x=0))
    show_fig(tier_fig, key="cate_tier")

    colA, colB = st.columns(2)
    for col, key in ((colA, "D1"), (colB, "D2")):
        cr = seg[key]["cross"].copy()
        cr["saved"] = -cr["cate"]
        cr = cr.sort_values("saved", ascending=False)
        best, worst = cr.iloc[0], cr.iloc[-1]
        txt = (f"**{T_SHORT[key]}**: best return is {nice(best['product_segment'])} in {nice(best['season_regime'])} "
               f"({best['saved']:.1f} h saved, {int(best['n']):,} orders). ")
        if worst["saved"] <= 0.25:
            txt += (f"Weakest is {nice(worst['product_segment'])} in {nice(worst['season_regime'])} "
                    f"({H(worst['saved'], True)}): little or no benefit, so reserve capacity for other orders.")
        else:
            txt += (f"Even the weakest cell, {nice(worst['product_segment'])} in {nice(worst['season_regime'])}, "
                    f"still saves {worst['saved']:.1f} h.")
        col.markdown(txt)

# ======================================================================================
# TAB 3 - Benchmarks and policy rules
# ======================================================================================
with tab3:
    st.markdown("#### Naive difference vs. debiased (DML-IRM) effect")
    a = art["DML_IRM_ATE"]
    disp = pd.DataFrame({
        "Lever": [T_SHORT[k] for k in a["Treatment"]],
        "Naive diff (h)": a["Naive_Diff_Hrs"], "DML-IRM ATE (h)": a["DML_IRM_ATE_Hrs"], "Std. error": a["Std_Error"],
        "95% CI (h)": [f"[{lo:.2f}, {hi:.2f}]" for lo, hi in zip(a["CI_95_Low"], a["CI_95_High"])],
        "p-value": [fmt_p(p) for p in a["p_value"]],
        "g0 R\u00b2": a["g0_R2"], "m0 AUC": a["m0_AUC"], "Extreme propensity (%)": a["Extreme_Propensity_Pct"],
        "Overlap": ["Pass" if x < 1.0 else "Review" for x in a["Extreme_Propensity_Pct"]],
    })
    show_df(disp, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                 for c in ("Naive diff (h)", "DML-IRM ATE (h)", "g0 R\u00b2", "m0 AUC",
                                           "Extreme propensity (%)")} |
                                {"Std. error": st.column_config.NumberColumn(format="%.3f")})
    st.caption(f"Engine: {a['Engine'].iloc[0]}, {meta['n_folds']}-fold cross-fitting, seed {meta['seed']}. "
               "g0 R\u00b2 is the out-of-fold fit of the control-outcome model; m0 AUC is the out-of-fold "
               "discrimination of the propensity model; overlap passes when under 1% of orders have propensity "
               "below 0.02 or above 0.98.")

    labels = [T_SHORT[k] for k in a["Treatment"]]
    fig = go.Figure()
    for lab, n_, d_ in zip(labels, a["Naive_Diff_Hrs"], a["DML_IRM_ATE_Hrs"]):
        fig.add_trace(go.Scatter(x=[n_, d_], y=[lab, lab], mode="lines", line=dict(color="#B9C0D0", width=4),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=a["Naive_Diff_Hrs"], y=labels, mode="markers", name="Naive difference",
                             marker=dict(symbol="diamond-open", size=15, color=SLATE, line=dict(width=2.5, color=SLATE))))
    fig.add_trace(go.Scatter(x=a["DML_IRM_ATE_Hrs"], y=labels, mode="markers", name="DML-IRM (95% CI)",
                             marker=dict(size=13, color=LAPIS),
                             error_x=dict(type="data", symmetric=False,
                                          array=(a["CI_95_High"] - a["DML_IRM_ATE_Hrs"]).to_numpy(),
                                          arrayminus=(a["DML_IRM_ATE_Hrs"] - a["CI_95_Low"]).to_numpy(),
                                          thickness=2.5, width=8, color=LAPIS)))
    fig.add_vline(x=0, line_dash="dot", line_color=SLATE)
    fig.update_layout(height=280, xaxis_title="Effect on delay (hours; negative = faster)",
                      legend=dict(orientation="h", y=1.18, x=0), yaxis=dict(autorange="reversed"))
    show_fig(fig, key="forest")
    st.caption("The gap between the hollow diamond and the dot is the confounding bias that DML-IRM removes.")

    st.markdown("#### Four fulfillment bundles, population view")
    vt = POL["value_table"].merge(POL["optimal_share"], on="Policy")
    vdisp = pd.DataFrame({
        "Policy": vt["Policy"], "Orders observed": vt["N_Observed"], "Raw mean delay (h)": vt["Naive_Mean_Delay_Hrs"],
        "Adjusted mean delay (h)": vt["DR_Mean_Delay_Hrs"],
        "Effect vs standard (h)": [f"{e:+.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "\u2212") if k else "baseline"
                                   for k, (e, lo, hi) in enumerate(zip(vt["Effect_vs_Standard_Hrs"], vt["Effect_CI_Low"],
                                                                       vt["Effect_CI_High"]))],
        "Orders where it is predicted best (%)": vt["Share_Orders_Pct"],
    })
    show_df(vdisp, column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                                  ("Raw mean delay (h)", "Adjusted mean delay (h)",
                                   "Orders where it is predicted best (%)")})

    st.markdown("#### If-then rules from the policy trees")
    depth = st.radio("Tree depth", [2, 3], index=1, horizontal=True, key="tree_depth")
    cols = st.columns(2)
    for col, key in zip(cols, ("D1", "D2")):
        tree = art["policy_trees"][key][depth]
        s = tree["summary"]
        with col:
            st.markdown(f"**{T_SHORT[key]}**")
            st.caption(f"Following these rules saves about {s['policy_gain_honest_hrs']:.1f} h per order "
                       f"(sample-split estimate) versus never using the lever; applying it to every order saves "
                       f"{s['treat_all_gain_hrs']:.1f} h. The lever is recommended for {s['share_treated_pct']:.0f}% of orders.")
            for r in tree["rules"]:
                apply_it = r["Action"] == "Apply"
                colr = T_COLORS[key] if apply_it else "#B9C0D0"
                conds = ' <i>and</i> '.join(esc(c) for c in r["Conditions"])
                head = badge("Apply", "ok") if apply_it else badge("Do not apply", "mute")
                sig = "" if r["Significant"] else " " + badge("CI includes 0", "warn")
                saves = f" &nbsp;|&nbsp; saves {r['Expected_Reduction_Hrs']:.1f} h per order" if apply_it else ""
                st.markdown(
                    f'<div class="rule" style="--c:{colr}"><div class="top"><span>{head}{sig}</span>'
                    f'<span style="color:{SLATE};font-size:.84rem">{r["N"]:,} orders ({r["Share_Pct"]:.1f}%)</span></div>'
                    f'<div class="if"><i>If</i> {conds}</div><div class="m"><b>{H(r["CATE_Hrs"], True)}</b> '
                    f'expected change in delay [{r["CI_Low"]:.1f}, {r["CI_High"]:.1f}]'.replace("[-", "[\u2212")
                    .replace(", -", ", \u2212") + f'{saves}</div></div>',
                    unsafe_allow_html=True)

# ======================================================================================
# TAB 4 - Placebo refutation
# ======================================================================================
with tab4:
    st.markdown("#### Random-confounder refutation test")
    st.markdown(
        "A pure-noise column, `Random_Placebo_X`, has no causal link to delivery delay. If the model is sound, adding it "
        "to the confounder matrix should leave each estimated effect essentially unchanged. The test below re-fits "
        "DML-IRM live on a random subsample, with and without the noise column, using the same folds and seed.")

    s1, s2, s3, s4, s5 = st.columns([1.2, 1.4, 1, 1, 1.2])
    which = s1.selectbox("Lever", ["Both levers", "D1", "D2"], format_func=lambda k: k if k == "Both levers" else T_SHORT[k],
                         key="pl_which")
    n_total = len(df)
    n_sub = s2.slider("Subsample size", min(2000, n_total), n_total, min(20000, n_total), step=1000 if n_total > 5000 else 100,
                      key="pl_n")
    n_folds = s3.selectbox("Folds", [2, 3, 5], index=1, key="pl_folds")
    n_noise = s4.selectbox("Noise columns", [1, 2, 3], index=0, key="pl_noise")
    tol_pct = s5.slider("Max shift allowed (% of ATE)", 2, 25, 10, key="pl_tol")
    st.caption(f"Sampling seed is fixed at {tpd.SEED}. A smaller subsample or fewer folds runs faster but gives a wider standard error.")

    @st.cache_data(show_spinner=False)
    def run_placebo(_df, _pre, data_key, treatment, n_rows, folds, noise_cols, seed):
        return tpd.placebo_refutation(_df, _pre, treatment, n_rows, n_folds=folds, seed=seed, n_placebo=noise_cols)

    params = (which, n_sub, n_folds, n_noise)
    if st.button("Run refutation test", type="primary", key="pl_run"):
        keys = ["D1", "D2"] if which == "Both levers" else [which]
        results = []
        with st.spinner("Re-estimating DML-IRM with and without Random_Placebo_X ..."):
            for k in keys:
                results.append(run_placebo(df, art["preprocessor"], f"{data_file}:{data_file.stat().st_mtime}", k,
                                           int(n_sub), int(n_folds), int(n_noise), tpd.SEED))
        st.session_state["placebo"] = {"params": params, "results": results}

    pl = st.session_state.get("placebo")
    if pl is None:
        st.info("Choose your settings and press **Run refutation test**.")
    else:
        if pl["params"] != params:
            st.warning("Settings changed since the last run. Press **Run refutation test** to refresh.")
        for r in pl["results"]:
            key = r["treatment"]
            tol_h = max(tol_pct / 100 * abs(r["baseline_ate"]), 0.05)
            passed = abs(r["delta"]) <= tol_h
            lo, hi = r["perturbed_ate"] - 1.96 * r["perturbed_se"], r["perturbed_ate"] + 1.96 * r["perturbed_se"]
            covers = lo <= r["baseline_ate"] <= hi
            shift_pct = abs(r["delta"]) / max(abs(r["baseline_ate"]), 1e-9) * 100
            st.markdown(f"##### {T_SHORT[key]}  " + badge("PASS: stable" if passed else "FAIL: estimate moved",
                                                          "ok" if passed else "risk"), unsafe_allow_html=True)
            g1, g2 = st.columns([1, 1.5])
            with g1:
                gmax = max(tol_pct * 3, shift_pct * 1.3, 5)
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number", value=shift_pct, number=dict(suffix="%", valueformat=".2f"),
                    title=dict(text="Shift in ATE after adding noise", font=dict(size=14)),
                    gauge=dict(axis=dict(range=[0, gmax]), bar=dict(color=JADE if passed else VERMILION),
                               steps=[dict(range=[0, tol_pct], color="#DDF1EA"),
                                      dict(range=[tol_pct, gmax], color="#F8DFD9")],
                               threshold=dict(line=dict(color=INK, width=3), value=tol_pct))))
                gauge.update_layout(height=260)
                show_fig(gauge, key=f"gauge_{key}")
            with g2:
                comp = go.Figure()
                comp.add_trace(go.Scatter(
                    x=[r["baseline_ate"], r["perturbed_ate"]], y=["Baseline", "With Random_Placebo_X"], mode="markers",
                    marker=dict(size=13, color=[SLATE, T_COLORS[key]]),
                    error_x=dict(type="data", array=[1.96 * r["baseline_se"], 1.96 * r["perturbed_se"]], thickness=2.5,
                                 width=8, color=INK),
                    hovertemplate="%{y}<br>ATE %{x:.3f} h<extra></extra>"))
                comp.add_vline(x=ATE.loc[key, "DML_IRM_ATE_Hrs"], line_dash="dot", line_color=SLATE,
                               annotation_text="full-sample ATE", annotation_position="top")
                comp.update_layout(height=260, xaxis_title="ATE (hours) with 95% CI", yaxis=dict(autorange="reversed"))
                show_fig(comp, key=f"comp_{key}")
            res = pd.DataFrame({
                "Check": ["Baseline ATE (subsample)", "Perturbed ATE (with noise)", "Delta (hours)",
                          "Allowed shift (hours)", "Perturbed 95% CI covers baseline"],
                "Value": [f"{r['baseline_ate']:.3f} h (SE {r['baseline_se']:.3f})",
                          f"{r['perturbed_ate']:.3f} h (SE {r['perturbed_se']:.3f})", f"{r['delta']:+.3f} h",
                          f"\u00b1{tol_h:.3f} h", "Yes" if covers else "No"]})
            show_df(res)
            st.caption(f"{r['n']:,} orders, {r['n_folds']}-fold cross-fitting, {r['n_placebo']} noise column(s), "
                       f"engine: {r['engine']}.")
        st.markdown(
            f'<div class="card"><b>How to read this.</b> A pass means the estimate moved by no more than the allowed '
            f'share of the baseline effect when a meaningless feature was added. That supports the claim that the nuisance '
            f'models regularise away useless columns and that the sourcing advice will not be distorted by irrelevant '
            f'fields in real ERP data. A pass does not prove that every real confounder is measured.</div>',
            unsafe_allow_html=True)

st.caption(f"Artifacts built {meta['created_utc']} | {meta['n_rows']:,} orders | seed {meta['seed']} | "
           f"python {meta['python']}")
