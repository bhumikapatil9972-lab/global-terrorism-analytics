import warnings
from pathlib import Path

import circlify
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

# All ML algorithms live in ml_algorithms.py (same folder as this file)
from ml_algorithms import ALGORITHMS

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------
# PAGE SETTINGS
# ------------------------------------------------------------
st.set_page_config(
    page_title="Global Terrorism Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌍 Global Terrorism Analytics Dashboard")
st.caption("Historical data exploration • Interactive visualizations • Machine learning pattern analysis")

# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Maps possible column names in different versions of the dataset
# to the standard names used in this dashboard.
ALIASES = {
    "year": "Year", "iyear": "Year",
    "month": "Month", "imonth": "Month",
    "country": "Country", "country_txt": "Country",
    "region": "Region", "region_txt": "Region",
    "attacktype": "AttackType", "attacktype1_txt": "AttackType", "attack_type": "AttackType",
    "target": "Target", "targtype1_txt": "Target", "target_type": "Target",
    "weapon": "Weapon", "weaptype1_txt": "Weapon", "weapon_type": "Weapon",
    "group": "Group", "gname": "Group",
    "killed": "Killed", "nkill": "Killed",
    "wounded": "Wounded", "nwound": "Wounded",
    "success": "Success",
    "latitude": "Latitude", "lat": "Latitude",
    "longitude": "Longitude", "lon": "Longitude", "long": "Longitude",
}


def find_csv() -> Path | None:
    """Look for the dataset in the same folder as this script.
    Accepts any spelling like globalterrorism.csv / globalterriorism.csv."""
    preferred = ["globalterrorism.csv", "globalterriorism.csv"]
    for name in preferred:
        p = BASE_DIR / name
        if p.exists():
            return p
    for p in sorted(BASE_DIR.glob("*.csv")):
        n = p.name.lower()
        if "global" in n and "terr" in n:
            return p
    csvs = sorted(BASE_DIR.glob("*.csv"))
    return csvs[0] if csvs else None


@st.cache_data(show_spinner="Loading dataset...")
def load_data(path_str: str) -> pd.DataFrame:
    # Load only the columns the dashboard needs (the full file has 135 columns).
    wanted = set(ALIASES.keys())
    df = pd.read_csv(
        path_str,
        encoding="latin-1",
        low_memory=False,
        usecols=lambda c: c.strip().lower() in wanted,
    )

    # The dataset has numeric code columns (e.g. "region") next to text columns
    # (e.g. "region_txt"). Keep the text ones so names don't collide after renaming.
    lowered = {c: c.strip().lower() for c in df.columns}
    txt_bases = {n[:-4] for n in lowered.values() if n.endswith("_txt")}
    df = df.drop(columns=[c for c, n in lowered.items() if n in txt_bases])

    df = df.rename(columns={c: ALIASES.get(c.strip().lower(), c) for c in df.columns})
    # Safety net: never allow duplicate column names
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Make sure the columns we use exist
    text_cols = ["Country", "Region", "AttackType", "Target", "Weapon", "Group"]
    num_cols = ["Year", "Month", "Killed", "Wounded", "Success", "Latitude", "Longitude"]
    for c in text_cols:
        if c not in df.columns:
            df[c] = "Unknown"
        df[c] = df[c].fillna("Unknown").astype(str)
    for c in num_cols:
        if c not in df.columns:
            df[c] = pd.NA
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Killed"] = df["Killed"].fillna(0)
    df["Wounded"] = df["Wounded"].fillna(0)
    df["Casualties"] = df["Killed"] + df["Wounded"]
    df = df.dropna(subset=["Year"]).copy()
    df["Year"] = df["Year"].astype(int)
    return df


csv_path = find_csv()
if csv_path is None:
    st.error(
        f"No CSV file found in:\n\n`{BASE_DIR}`\n\n"
        "Place your dataset (e.g. `globalterrorism.csv`) in the same folder as `dashboard_v2.py`."
    )
    st.stop()

try:
    df = load_data(str(csv_path))
except Exception as e:
    st.error(f"Failed to load `{csv_path.name}`: {e}")
    st.stop()

df = df.loc[:, ~df.columns.duplicated(keep="last")].copy()

if df.empty:
    st.warning("The dataset is empty.")
    st.stop()

# ------------------------------------------------------------
# SIDEBAR FILTERS
# ------------------------------------------------------------
st.sidebar.header("🔎 Filters")
st.sidebar.caption(f"Data file: {csv_path.name}")

y_min, y_max = int(df["Year"].min()), int(df["Year"].max())
if y_min < y_max:
    year_range = st.sidebar.slider("Year range", y_min, y_max, (y_min, y_max))
else:
    year_range = (y_min, y_max)

regions = sorted(df["Region"].unique())
sel_regions = st.sidebar.multiselect("Region", regions, default=regions)

countries_avail = sorted(df[df["Region"].isin(sel_regions)]["Country"].unique())
sel_countries = st.sidebar.multiselect("Country (leave empty for all)", countries_avail)

attack_types = sorted(df["AttackType"].unique())
sel_attacks = st.sidebar.multiselect("Attack type", attack_types, default=attack_types)

mask = (
    df["Year"].between(year_range[0], year_range[1])
    & df["Region"].isin(sel_regions)
    & df["AttackType"].isin(sel_attacks)
)
if sel_countries:
    mask &= df["Country"].isin(sel_countries)

fdf = df[mask]

if fdf.empty:
    st.warning("No data matches the selected filters. Please adjust them.")
    st.stop()

# ------------------------------------------------------------
# KPI METRICS
# ------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total incidents", f"{len(fdf):,}")
k2.metric("Total killed", f"{int(fdf['Killed'].sum()):,}")
k3.metric("Total wounded", f"{int(fdf['Wounded'].sum()):,}")
k4.metric("Countries affected", f"{fdf['Country'].nunique():,}")

st.divider()

# ------------------------------------------------------------
# MACHINE-LEARNING HELPERS (shared by every algorithm in ml_algorithms.py)
# ------------------------------------------------------------
# ML-HELPERS-START
ML_FEATURES = ["Year", "Month", "Country", "Region", "Target", "Weapon"]
ML_TARGET = "AttackType"
CATEGORICAL = ["Country", "Region", "Target", "Weapon"]
NUMERIC = ["Year", "Month"]


@st.cache_resource(show_spinner="Preparing data...")
def prepare_data(_df):
    """80/20 stratified split + encoding. Shared by all algorithms."""
    ml_df = _df[ML_FEATURES + [ML_TARGET]].copy()
    ml_df = ml_df[ml_df[ML_TARGET].notna() & (ml_df[ML_TARGET] != "Unknown")].copy()

    train_idx, test_idx = train_test_split(
        ml_df.index, test_size=0.20, random_state=42, stratify=ml_df[ML_TARGET]
    )
    train_df, test_df = ml_df.loc[train_idx].copy(), ml_df.loc[test_idx].copy()

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    train_df[CATEGORICAL] = enc.fit_transform(train_df[CATEGORICAL])
    test_df[CATEGORICAL] = enc.transform(test_df[CATEGORICAL])

    for col in NUMERIC:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce").fillna(-1)
        test_df[col] = pd.to_numeric(test_df[col], errors="coerce").fillna(-1)

    return train_df, test_df


@st.cache_resource(show_spinner="Training model...")
def train_model(algo_name, _algo, _train_df):
    model = _algo["build"]()
    model.fit(_train_df[ML_FEATURES], _train_df[ML_TARGET])
    return model


@st.cache_resource
def train_baseline(_train_df):
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(_train_df[ML_FEATURES], _train_df[ML_TARGET])
    return dummy


def _score(model, X, y):
    pred = model.predict(X)
    return (
        accuracy_score(y, pred),
        f1_score(y, pred, average="weighted", zero_division=0),
        pred,
    )


def render_ml_section(df, algo_name, filtered_index):
    """Train (cached) and display results for one algorithm.

    df              : the full dataframe
    algo_name       : name of the algorithm (key of ALGORITHMS)
    filtered_index  : index of rows that match the sidebar filters
    """
    algo = ALGORITHMS[algo_name]
    train_df, test_df = prepare_data(df)
    model = train_model(algo_name, algo, train_df)
    dummy = train_baseline(train_df)

    sel_idx = test_df.index.intersection(filtered_index)

    if len(sel_idx) == 0:
        st.warning("No held-out test records match the current filters.")
    else:
        X = test_df.loc[sel_idx, ML_FEATURES]
        y = test_df.loc[sel_idx, ML_TARGET]
        accuracy, weighted_f1, predictions = _score(model, X, y)

        st.markdown(f"#### {algo_name}: results for current dashboard selection")
        m1, m2, m3 = st.columns(3)
        m1.metric("Test records", f"{len(sel_idx):,}")
        m2.metric("Accuracy", f"{accuracy * 100:.2f}%")
        m3.metric("Weighted F1 Score", f"{weighted_f1:.2f}")
        st.caption(
            "Metrics are calculated only on held-out test records "
            "matching the current dashboard filters."
        )

        base_acc = accuracy_score(y, dummy.predict(X))
        st.caption(
            f"Baseline (always predict the most common attack type): {base_acc * 100:.2f}%  "
            f"→  model gain: {(accuracy - base_acc) * 100:+.1f} points"
        )

        # Confusion matrix
        labels = [c for c in model.classes_ if c in set(y) or c in set(predictions)]
        cm = confusion_matrix(y, predictions, labels=labels, normalize="true")
        cm = np.nan_to_num(cm)
        fig_cm = px.imshow(
            cm, x=labels, y=labels, text_auto=".2f",
            color_continuous_scale="Blues", aspect="auto", height=550,
            labels=dict(x="Predicted", y="Actual", color="Share"),
        )
        st.markdown("#### Confusion matrix (each row sums to 1)")
        st.plotly_chart(fig_cm, use_container_width=True)

        # Per-class report
        rep = classification_report(
            y, predictions, labels=labels, output_dict=True, zero_division=0
        )
        st.markdown("#### Per-attack-type precision, recall and F1")
        st.dataframe(pd.DataFrame(rep).T.round(2), use_container_width=True)

        # Feature importance (only for algorithms that provide it)
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=ML_FEATURES).sort_values()
            fig_imp = px.bar(imp, orientation="h", height=300,
                             labels=dict(value="Importance", index="Feature"))
            fig_imp.update_layout(showlegend=False)
            st.markdown("#### Which features matter most")
            st.plotly_chart(fig_imp, use_container_width=True)

        # Compare all algorithms
        if len(ALGORITHMS) > 1:
            if st.checkbox("Compare all algorithms on this selection"):
                rows = [{"Algorithm": "Baseline (most common)",
                         "Accuracy %": round(base_acc * 100, 2), "Weighted F1": None}]
                for name, mod in ALGORITHMS.items():
                    mdl = train_model(name, mod, train_df)
                    acc, f1, _ = _score(mdl, X, y)
                    rows.append({"Algorithm": name,
                                 "Accuracy %": round(acc * 100, 2),
                                 "Weighted F1": round(f1, 3)})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("ℹ️ Model details"):
        st.markdown(algo["description"])
        st.markdown("""
- **Task:** multi-class classification of the **attack type** of an incident
- **Features:** Year, Month, Country, Region, Target type, Weapon type
- **Encoding:** ordinal encoding for categorical columns (unseen categories → -1)
- **Data:** incidents with an unknown attack type are removed
- **Split:** 80/20 stratified train/test, fixed seed (42), same split for every algorithm
- **Evaluation:** only on held-out test records matching the current sidebar filters
- **Note:** weapon type is a strong clue for attack type, so this is classification from incident context, not forecasting
""")
# ML-HELPERS-END

# ------------------------------------------------------------
# TABS
# ------------------------------------------------------------
tab_over, tab_map, tab_break, tab_ml, tab_data = st.tabs(
    ["📈 Overview", "🗺️ Map", "📊 Breakdowns", "🤖 ML Analysis", "🗂️ Data"]
)


# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab_over:
    st.subheader("💡 Key Insights")

    peak_year = int(fdf["Year"].value_counts().idxmax())
    peak_count = int((fdf["Year"] == peak_year).sum())
    top_attack = fdf["AttackType"].value_counts().idxmax()
    top_country = fdf["Country"].value_counts().idxmax()

    a, b, c = st.columns(3)
    a.metric("Peak incident year", peak_year, f"{peak_count:,} incidents")
    b.metric("Most common attack type", top_attack)
    c.metric("Country with most incidents", top_country)

    c1, c2 = st.columns(2)

    by_year = fdf.groupby("Year").size().reset_index(name="Incidents")
    fig = px.line(by_year, x="Year", y="Incidents", title="Incidents per year", markers=True)
    c1.plotly_chart(fig, use_container_width=True)

    cas_year = fdf.groupby("Year")[["Killed", "Wounded"]].sum().reset_index()
    fig = px.area(cas_year, x="Year", y=["Killed", "Wounded"], title="Casualties per year")
    c2.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    top_c = fdf["Country"].value_counts().head(15).reset_index()
    top_c.columns = ["Country", "Incidents"]
    fig = px.bar(top_c.sort_values("Incidents"), x="Incidents", y="Country",
                 orientation="h", title="Top 15 countries by incidents")
    c3.plotly_chart(fig, use_container_width=True)

    by_reg = fdf["Region"].value_counts().reset_index()
    by_reg.columns = ["Region", "Incidents"]
    fig = px.bar(by_reg.sort_values("Incidents"), x="Incidents", y="Region",
                 orientation="h", title="Incidents by region")
    c4.plotly_chart(fig, use_container_width=True)


# ============================================================
# TAB 2: MAP
# ============================================================
with tab_map:
    st.subheader("🗺️ Interactive Incident Map")
    view = st.radio(
        "Choose view",
        ["Density Map", "Incident Points", "Country Summary"],
        horizontal=True,
    )

    geo = fdf.dropna(subset=["Latitude", "Longitude"])

    if view != "Country Summary" and geo.empty:
        st.warning("No incidents with map coordinates match the current filters.")
    else:
        if view == "Density Map":
            # weight = deaths + 1, so every incident counts and deadly ones count more
            geo = geo.assign(weight=geo["Killed"].fillna(0) + 1)
            fig = px.density_map(
                geo, lat="Latitude", lon="Longitude", z="weight", radius=8,
                center=dict(lat=20, lon=30), zoom=1.3, height=620,
                map_style="open-street-map", color_continuous_scale="YlOrRd",
            )

        elif view == "Incident Points":
            n = st.slider("Points to plot", 1000, 10000, 5000, step=1000)
            sample = geo.sample(min(n, len(geo)), random_state=42)
            st.caption(
                f"Showing a random sample of {len(sample):,} of {len(geo):,} incidents for speed."
            )
            fig = px.scatter_map(
                sample, lat="Latitude", lon="Longitude", color="AttackType",
                hover_name="Country",
                hover_data={"Year": True, "Killed": True,
                            "Latitude": False, "Longitude": False},
                zoom=1.3, height=620, map_style="open-street-map", opacity=0.7,
            )

        else:  # Country Summary
            by_c = (
                fdf.groupby("Country")
                .agg(incidents=("Country", "size"), killed=("Killed", "sum"))
                .reset_index()
            )
            fig = px.choropleth(
                by_c, locations="Country", locationmode="country names",
                color="incidents", hover_data=["killed"],
                color_continuous_scale="Reds", height=620,
            )
            fig.update_geos(showcountries=True, showframe=False)

        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# TAB 3: BREAKDOWNS
# ============================================================
with tab_break:
    c1, c2 = st.columns(2)

    at = fdf["AttackType"].value_counts().reset_index()
    at.columns = ["AttackType", "Incidents"]
    fig = px.pie(at, names="AttackType", values="Incidents", title="Attack types", hole=0.4)
    c1.plotly_chart(fig, use_container_width=True)

    tg = fdf["Target"].value_counts().head(12).reset_index()
    tg.columns = ["Target", "Incidents"]
    fig = px.bar(tg.sort_values("Incidents"), x="Incidents", y="Target",
                 orientation="h", title="Top target types")
    c2.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    wp = fdf["Weapon"].value_counts().head(10).reset_index()
    wp.columns = ["Weapon", "Incidents"]
    fig = px.bar(wp.sort_values("Incidents"), x="Incidents", y="Weapon",
                 orientation="h", title="Top weapon types")
    c3.plotly_chart(fig, use_container_width=True)

    gr = fdf[fdf["Group"].str.lower() != "unknown"]["Group"].value_counts().head(10).reset_index()
    gr.columns = ["Group", "Incidents"]
    if gr.empty:
        c4.info("No named groups in the current selection.")
    else:
        fig = px.bar(gr.sort_values("Incidents"), x="Incidents", y="Group",
                     orientation="h", title="Most active groups")
        c4.plotly_chart(fig, use_container_width=True)


# ============================================================
# TAB 4: ML ANALYSIS
# ============================================================
with tab_ml:
    # ---------- Part A: Country event analysis ----------
    st.subheader("🤖 Country Event Analysis")
    st.caption(
        "Compare historical incident patterns and identify unusual "
        "years in the selected countries."
    )

    countries = sorted(fdf["Country"].unique())

    if len(countries) < 2:
        st.warning("Please select at least two countries in the sidebar.")
    else:
        # 1. Country summary cards
        summary = (
            fdf.groupby("Country")
            .agg(
                Incidents=("Year", "size"),
                Killed=("Killed", "sum"),
                Wounded=("Wounded", "sum"),
            )
            .reindex(countries)
            .reset_index()
        )
        summary["Casualties"] = summary["Killed"] + summary["Wounded"]

        st.subheader("Country Overview")
        cols = st.columns(len(countries))
        for i, country in enumerate(countries):
            row = summary[summary["Country"] == country].iloc[0]
            with cols[i]:
                st.metric("Country", country)
                st.metric("Total incidents", f"{int(row['Incidents']):,}")
                st.metric("Total killed", f"{int(row['Killed']):,}")
                st.metric("Total wounded", f"{int(row['Wounded']):,}")

        st.divider()

        # 2. Compare yearly incident trends
        st.subheader("📈 Yearly Incident Comparison")
        yearly = (
            fdf.groupby(["Year", "Country"])
            .size()
            .reset_index(name="Incidents")
        )
        fig = px.line(
            yearly, x="Year", y="Incidents", color="Country", markers=True,
            title="Incidents per Year by Country", template="plotly_dark",
        )
        fig.update_layout(height=430, hovermode="x unified", legend_title_text="Country")
        st.plotly_chart(fig, use_container_width=True)

        # 3. Compare casualties
        st.subheader("📊 Casualty Comparison")
        casualty_data = summary.melt(
            id_vars="Country",
            value_vars=["Killed", "Wounded"],
            var_name="Category",
            value_name="Total",
        )
        fig = px.bar(
            casualty_data, x="Country", y="Total", color="Category",
            barmode="group", text_auto=",",
            title="Total Recorded Fatalities and Injuries", template="plotly_dark",
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

        # 4. Attack type vs weapon category
        st.subheader("📊 Attack Type and Weapon Category Analysis")
        st.caption(
            "Explore historical incident counts across attack types "
            "and weapon categories."
        )
        weapon_attack = (
            fdf.groupby(["AttackType", "Weapon"])
            .size()
            .reset_index(name="Incidents")
        )
        fig = px.bar(
            weapon_attack, x="Incidents", y="AttackType", color="Weapon",
            orientation="h", barmode="stack",
            title="Attack Types by Weapon Category",
            labels={
                "Incidents": "Number of Incidents",
                "AttackType": "Attack Type",
                "Weapon": "Weapon Category",
            },
        )
        fig.update_layout(height=550, template="plotly_white", legend_title="Weapon Category")
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Part B: Packed bubble chart ----------
    st.divider()
    st.subheader("🌍 Most Affected Countries by Attack Type")
    st.caption("The chart follows the Attack Type filter selected in the dashboard sidebar.")

    bubble_data = (
        fdf.groupby(["Country", "AttackType"])
        .agg(Incidents=("Year", "size"), Casualties=("Casualties", "sum"))
        .reset_index()
        .sort_values("Incidents", ascending=False)
        .head(40)
    )

    if not bubble_data.empty:
        # Unique identity for each country + attack type
        bubble_data["BubbleID"] = bubble_data["Country"] + " | " + bubble_data["AttackType"]

        circle_input = [
            {"id": row["BubbleID"], "datum": int(row["Incidents"])}
            for _, row in bubble_data.iterrows()
        ]

        circles = circlify.circlify(
            circle_input,
            show_enclosure=False,
            target_enclosure=circlify.Circle(x=0, y=0, r=1),
        )

        lookup = bubble_data.set_index("BubbleID")

        attack_colors = px.colors.qualitative.Bold
        attack_types_in_chart = sorted(bubble_data["AttackType"].unique())
        color_map = {
            attack: attack_colors[i % len(attack_colors)]
            for i, attack in enumerate(attack_types_in_chart)
        }

        fig_bubble = go.Figure()

        for circle in circles:
            bubble_id = circle.ex["id"]
            details = lookup.loc[bubble_id]
            country = details["Country"]
            attack = details["AttackType"]

            fig_bubble.add_shape(
                type="circle",
                x0=circle.x - circle.r, y0=circle.y - circle.r,
                x1=circle.x + circle.r, y1=circle.y + circle.r,
                fillcolor=color_map[attack],
                line=dict(color="white", width=2),
            )

            fig_bubble.add_annotation(
                x=circle.x, y=circle.y, text=country, showarrow=False,
                font=dict(size=9, color="white"),
            )

            fig_bubble.add_trace(
                go.Scatter(
                    x=[circle.x], y=[circle.y],
                    mode="markers",
                    marker=dict(size=25, opacity=0.01),
                    customdata=[[
                        country, attack,
                        int(details["Incidents"]), int(details["Casualties"]),
                    ]],
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Attack Type: %{customdata[1]}<br>"
                        "Incidents: %{customdata[2]}<br>"
                        "Casualties: %{customdata[3]}"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                )
            )

        # Legend for attack types
        for attack, color in color_map.items():
            fig_bubble.add_trace(
                go.Scatter(
                    x=[None], y=[None], mode="markers",
                    marker=dict(size=12, color=color), name=attack,
                )
            )

        fig_bubble.update_layout(
            title="Country-wise Incidents Across Selected Attack Types",
            height=750,
            template="plotly_white",
            xaxis=dict(visible=False, range=[-1.05, 1.05]),
            yaxis=dict(visible=False, range=[-1.05, 1.05], scaleanchor="x", scaleratio=1),
            margin=dict(l=20, r=20, t=60, b=20),
            legend_title="Attack Type",
        )
        st.plotly_chart(fig_bubble, use_container_width=True)
        st.caption(
            "Bubble size represents incident count. "
            "Bubble colour represents attack type. "
            "Hover for country-wise details."
        )
    else:
        st.warning("No records match the current dashboard filters.")

    # ---------- Part C: Attack-type classification (choose an algorithm) ----------
    st.divider()
    st.subheader("🌲 Attack Type Classification")

    algo_name = st.selectbox("Choose algorithm", list(ALGORITHMS.keys()))

    ml_filter_mask = (
        df["Year"].between(year_range[0], year_range[1])
        & df["Region"].isin(sel_regions)
        & df["AttackType"].isin(sel_attacks)
    )
    if sel_countries:
        ml_filter_mask &= df["Country"].isin(sel_countries)

    render_ml_section(df, algo_name, df.index[ml_filter_mask])


# ============================================================
# TAB 5: DATA
# ============================================================
with tab_data:
    st.subheader("🗂️ Filtered Data")
    show_cols = ["Year", "Month", "Country", "Region", "AttackType",
                 "Target", "Weapon", "Group", "Killed", "Wounded"]
    st.caption(f"Showing the first 5,000 of {len(fdf):,} records matching the current filters.")
    st.dataframe(fdf[show_cols].head(5000), use_container_width=True)
