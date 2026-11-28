# CovidWatch Malaysia - COVID-19 Surge Early Warning Dashboard
# Student Name: JUGENRAA A/L MOORTHY
# Matric Number: DI250158
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CovidWatch Malaysia", page_icon="🦠", layout="wide")

# ---------- 1. LOAD DATA (output of the Colab ML pipeline) ----------
@st.cache_data
def load_data():
    df = pd.read_csv("covid_dashboard_data.csv", parse_dates=["week_start"])
    return df.sort_values(["state", "week_start"])

df = load_data()

ACTIONS = {
    "RED": ["Activate surge hospital beds and ICU capacity",
            "Deploy mobile vaccination & testing teams",
            "Enforce SOP compliance checks at hotspots"],
    "AMBER": ["Alert district health offices",
              "Increase testing in high-growth districts",
              "Prepare hospital staff rosters"],
    "GREEN": ["Routine surveillance",
              "Continue vaccination & public awareness"],
}

def alert_level(risk):
    if risk >= 70:
        return "RED"
    if risk >= 40:
        return "AMBER"
    return "GREEN"

# ---------- 2. SIDEBAR FILTERS ----------
st.sidebar.header("🔎 Filters")
states = ["All Malaysia"] + sorted(df["state"].unique())
state = st.sidebar.selectbox("State / Federal Territory", states)

min_d, max_d = df["week_start"].min().date(), df["week_start"].max().date()
date_range = st.sidebar.slider("Date range", min_value=min_d, max_value=max_d,
                               value=(pd.Timestamp("2021-01-04").date(), pd.Timestamp("2022-12-26").date()),
                               format="DD MMM YYYY")
threshold = st.sidebar.slider("Surge threshold (cases per 100k / week)", 25, 300, 100, step=25)

# ---------- 3. FILTER + AGGREGATE ----------
if state == "All Malaysia":
    view = df.groupby("week_start").agg(
        cases_total=("cases_total", "sum"), pop=("pop", "sum"),
        cases_child=("cases_child", "sum"), cases_adolescent=("cases_adolescent", "sum"),
        cases_adult=("cases_adult", "sum"), cases_elderly=("cases_elderly", "sum")).reset_index()
    # population-weighted risk across states
    w = df.assign(wr=df["risk_pct"] * df["pop"]).groupby("week_start")["wr"].sum().values
    view["risk_pct"] = (w / view["pop"]).round(1)
    view["cases_per_100k"] = (view["cases_total"] / view["pop"] * 100000).round(2)
    view["lag1_per_100k"] = view["cases_per_100k"].shift(1)
else:
    view = df[df["state"] == state].copy()

start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
view = view[(view["week_start"] >= start) & (view["week_start"] <= end)].copy()

if view.empty:
    st.warning("No data for this selection. Widen the date range.")
    st.stop()

view["alert_level"] = view["risk_pct"].apply(alert_level)
latest = view.iloc[-1]
baseline = view["cases_per_100k"].iloc[-5:-1].mean() if len(view) > 1 else latest["cases_per_100k"]
level = alert_level(latest["risk_pct"])

# ---------- 4. HEADER + KPI CARDS ----------
st.title("🦠 CovidWatch Malaysia")
st.caption("COVID-19 Surge Early Warning Dashboard · SDG 3: Good Health & Well-Being · "
           "Data: MOH Malaysia (covid19-public) · Model: Random Forest (ROC-AUC 0.995)")
st.markdown(f"**Viewing:** {state} · week of **{latest['week_start']:%d %b %Y}**")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Cases this week", f"{int(latest['cases_total']):,}")
k2.metric("Cases per 100k", f"{latest['cases_per_100k']:.1f}",
          delta=f"{latest['cases_per_100k'] - baseline:+.1f} vs 4-wk baseline", delta_color="inverse")
k3.metric("Surge risk next week", f"{latest['risk_pct']:.1f}%")
k4.metric("Weeks above threshold", int((view["cases_per_100k"] >= threshold).sum()))

# ---------- 5. FEVER CHART + GAUGE ----------
c1, c2 = st.columns([2, 1])
with c1:
    st.subheader("🌡️ Fever Chart: Weekly Cases per 100k")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["cases_per_100k"],
                             mode="lines", name="Cases per 100k", line=dict(color="#2563eb", width=2)))
    above = view[view["cases_per_100k"] >= threshold]
    fig.add_trace(go.Scatter(x=above["week_start"], y=above["cases_per_100k"], mode="markers",
                             name="Surge week", marker=dict(color="#dc2626", size=6)))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#dc2626",
                  annotation_text=f"Surge threshold ({threshold})", annotation_position="top left")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.1), yaxis_title="Cases per 100k")
    st.plotly_chart(fig, width="stretch")

with c2:
    st.subheader("🎯 Risk Gauge")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=float(latest["risk_pct"]), number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#111827"},
               "steps": [{"range": [0, 40], "color": "#22c55e"},
                         {"range": [40, 70], "color": "#f59e0b"},
                         {"range": [70, 100], "color": "#ef4444"}]}))
    gauge.update_layout(height=300, margin=dict(l=40, r=40, t=30, b=10))
    st.plotly_chart(gauge, width="stretch")
    colour = {"RED": "🔴", "AMBER": "🟠", "GREEN": "🟢"}[level]
    st.markdown(f"### {colour} {level} ALERT")

# ---------- 6. DIAGNOSTIC + PRESCRIPTIVE ----------
c3, c4 = st.columns([2, 1])
with c3:
    st.subheader("🔗 Diagnostic: Last Week vs This Week")
    sc = view.dropna(subset=["lag1_per_100k"])
    r = sc["lag1_per_100k"].corr(sc["cases_per_100k"]) if len(sc) > 2 else float("nan")
    fig2 = go.Figure(go.Scatter(x=sc["lag1_per_100k"], y=sc["cases_per_100k"], mode="markers",
                                marker=dict(color="#7c3aed", opacity=0.6), name="Week"))
    if len(sc) > 2:
        m, b = np.polyfit(sc["lag1_per_100k"], sc["cases_per_100k"], 1)
        xs = np.linspace(sc["lag1_per_100k"].min(), sc["lag1_per_100k"].max(), 50)
        fig2.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name="Trend",
                                  line=dict(color="#111827", dash="dot")))
    fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Cases per 100k LAST week", yaxis_title="Cases per 100k THIS week",
                       showlegend=False)
    st.plotly_chart(fig2, width="stretch")
    st.caption(f"Correlation r = {r:.2f}: COVID spreads in chains, so last week's level strongly predicts this week's.")

with c4:
    st.subheader("🚨 Recommended Action")
    box = {"RED": st.error, "AMBER": st.warning, "GREEN": st.success}[level]
    box(f"**{level} ALERT**, surge risk {latest['risk_pct']:.1f}%\n\n" +
        "\n".join(f"- {a}" for a in ACTIONS[level]))
    st.markdown("**Alert protocol**")
    st.markdown("🟢 < 40% Routine · 🟠 40–69% Prepare · 🔴 ≥ 70% Act now")

# ---------- 7. AGE GROUP BREAKDOWN ----------
st.subheader("👥 Cases by Age Group (selected period)")
ages = view[["cases_child", "cases_adolescent", "cases_adult", "cases_elderly"]].sum()
ages.index = ["Child (0-11)", "Adolescent (12-17)", "Adult (18-59)", "Elderly (60+)"]
fig3 = go.Figure(go.Bar(x=ages.index, y=ages.values, marker_color=["#60a5fa", "#34d399", "#2563eb", "#f97316"]))
fig3.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Cases")
st.plotly_chart(fig3, width="stretch")

st.caption("BIT34503 Data Science · Jugenraa A/L Moorthy (DI250158) · UTHM")
