from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import warnings
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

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
        "Place your dataset (e.g. `globalterrorism.csv`) in the same folder as `dashboard.py`."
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
# TABS
# ------------------------------------------------------------
tab_over, tab_map, tab_break, tab_ml, tab_data = st.tabs(
    ["📈 Overview", "🗺️ Map", "📊 Breakdowns", "🤖 ML Analysis", "🗂️ Data"]
)


# ---------------- Overview ----------------
with tab_over:
    st.subheader("💡 Key Insights")

    peak_year = int(fdf["Year"].value_counts().idxmax())
    peak_count = int((fdf["Year"] == peak_year).sum())
    top_attack = fdf["AttackType"].value_counts().idxmax()
    top_country = fdf["Country"].value_counts().idxmax()

    a, b, c = st.columns(3)
    a.metric("Peak incident year", peak_year,
             f"{peak_count:,} incidents")
    b.metric("Most common attack type", top_attack)
    c.metric("Country with most incidents", top_country)

    c1, c2 = st.columns(2)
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

# ---------------- Map ----------------
# ---------------- Map ----------------
with tab_map:
    st.subheader("🌍 Interactive Incident Map")

    geo = fdf.dropna(subset=["Latitude", "Longitude"]).copy()

    # Remove invalid geographic coordinates
    geo = geo[
        geo["Latitude"].between(-90, 90)
        & geo["Longitude"].between(-180, 180)
    ]

    if geo.empty:
        st.info("No valid geographic coordinates for the selected filters.")
    else:
        map_view = st.radio(
            "Choose map view",
            ["Density Map", "Incident Points", "Country Summary"],
            horizontal=True,
        )

        if map_view == "Density Map":
            st.caption(
                "Color intensity represents the concentration of "
                "recorded incident locations, not the severity of events."
            )

            fig = px.density_map(
                geo,
                lat="Latitude",
                lon="Longitude",
                radius=12,
                hover_name="Country",
                hover_data={
                    "Year": True,
                    "AttackType": True,
                    "Killed": True,
                    "Wounded": True,
                    "Latitude": False,
                    "Longitude": False,
                },
                zoom=0,
                map_style="carto-positron",
                title="Historical Incident Density",
                height=600,
            )

            st.plotly_chart(fig, use_container_width=True)

        elif map_view == "Incident Points":
            max_pts = 5000

            sample = (
                geo.sample(max_pts, random_state=42)
                if len(geo) > max_pts
                else geo
            )

            if len(geo) > max_pts:
                st.caption(
                    f"Displaying {max_pts:,} sampled incidents "
                    f"out of {len(geo):,} valid locations."
                )

            fig = px.scatter_geo(
                sample,
                lat="Latitude",
                lon="Longitude",
                color="Region",
                hover_name="Country",
                hover_data={
                    "Year": True,
                    "AttackType": True,
                    "Killed": True,
                    "Wounded": True,
                    "Latitude": False,
                    "Longitude": False,
                },
                projection="natural earth",
                title="Individual Incident Locations",
                height=600,
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            country_summary = (
                geo.groupby("Country")
                .agg(
                    Incidents=("Year", "size"),
                    Killed=("Killed", "sum"),
                    Wounded=("Wounded", "sum"),
                    Latitude=("Latitude", "mean"),
                    Longitude=("Longitude", "mean"),
                )
                .reset_index()
            )

            st.caption(
                "Each marker represents a country's average recorded "
                "incident coordinates. It is not a country boundary map."
            )

            fig = px.scatter_geo(
                country_summary,
                lat="Latitude",
                lon="Longitude",
                size="Incidents",
                color="Incidents",
                hover_name="Country",
                hover_data={
                    "Incidents": True,
                    "Killed": True,
                    "Wounded": True,
                    "Latitude": False,
                    "Longitude": False,
                },
                projection="natural earth",
                title="Country-wise Incident Summary",
                size_max=35,
                height=600,
            )

            st.plotly_chart(fig, use_container_width=True)
    geo = fdf.dropna(subset=["Latitude", "Longitude"])
    if geo.empty:
        st.info("No latitude/longitude data available for the current selection.")
    else:
        max_pts = 5000
        sample = geo.sample(max_pts, random_state=42) if len(geo) > max_pts else geo
        if len(geo) > max_pts:
            st.caption(f"Showing a random sample of {max_pts:,} of {len(geo):,} incidents for speed.")
        fig = px.scatter_geo(
            sample,
            lat="Latitude",
            lon="Longitude",
            color="Region",
            hover_name="Country",
            hover_data={"Year": True, "AttackType": True, "Killed": True,
                        "Latitude": False, "Longitude": False},
            projection="natural earth",
            title="Incident locations",
        )
        fig.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

# ---------------- Breakdowns ----------------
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

# ---------------- ML Analysis ----------------


with tab_ml:
    st.subheader("🤖 Country Event Analysis")
    st.caption(
        "Compare historical incident patterns and identify unusual "
        "years in the selected countries."
    )

    from sklearn.ensemble import IsolationForest

    countries = sorted(fdf["Country"].unique())

    if len(countries) < 2:
        st.warning(
            "Please select at least two countries in the sidebar."
        )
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

        summary["Casualties"] = (
            summary["Killed"] + summary["Wounded"]
        )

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
            yearly,
            x="Year",
            y="Incidents",
            color="Country",
            markers=True,
            title="Incidents per Year by Country",
            template="plotly_dark",
        )

        fig.update_layout(
            height=430,
            hovermode="x unified",
            legend_title_text="Country",
        )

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
            casualty_data,
            x="Country",
            y="Total",
            color="Category",
            barmode="group",
            text_auto=",",
            title="Total Recorded Fatalities and Injuries",
            template="plotly_dark",
        )

        fig.update_layout(height=400)

        st.plotly_chart(fig, use_container_width=True)

        # 4. ML anomaly detection on annual incident counts
        st.subheader("🧠 ML-Based Historical Anomaly Detection")

        st.write(
            "Isolation Forest identifies years with unusual incident "
            "counts compared with the historical pattern of each country."
        )

        start_year, end_year = year_range
        all_years = list(range(start_year, end_year + 1))

        anomaly_results = []

        for country in countries:
            country_data = fdf[fdf["Country"] == country]

            counts = (
                country_data.groupby("Year")
                .size()
                .reindex(all_years, fill_value=0)
            )

            if len(counts) < 8:
                continue

            model = IsolationForest(
                n_estimators=100,
                contamination=0.10,
                random_state=42,
            )

            labels = model.fit_predict(
                counts.to_numpy().reshape(-1, 1)
            )

            for year, count, label in zip(
                all_years, counts.to_numpy(), labels
            ):
                anomaly_results.append({
                    "Country": country,
                    "Year": year,
                    "Incidents": int(count),
                    "Pattern": (
                        "Unusual year" if label == -1
                        else "Within usual pattern"
                    ),
                })

        if anomaly_results:
            anomalies = pd.DataFrame(anomaly_results)

            fig = px.scatter(
                anomalies,
                x="Year",
                y="Incidents",
                color="Pattern",
                symbol="Pattern",
                facet_row="Country",
                hover_data=["Country", "Year", "Incidents", "Pattern"],
                title="Years with Unusual Incident Counts",
                color_discrete_map={
                    "Unusual year": "#ff6b6b",
                    "Within usual pattern": "#43c6ac",
                },
                template="plotly_dark",
            )

            fig.update_layout(height=500)

            st.plotly_chart(fig, use_container_width=True)

            unusual = anomalies[
                anomalies["Pattern"] == "Unusual year"
            ]

            st.markdown("**Detected unusual years**")

            if unusual.empty:
                st.info(
                    "No unusual years were flagged by this model "
                    "for the selected data."
                )
            else:
                st.dataframe(
                    unusual.sort_values(["Country", "Year"]),
                    use_container_width=True,
                    hide_index=True,
                )

            st.caption(
                "These are statistical anomalies in historical annual "
                "incident counts, not predictions of future attacks. "
                "Results depend on the selected filters and model settings."
            )

        else:
            st.info(
                "Select a year range covering at least eight years "
                "to enable anomaly detection."
            )
# ---------------- Data ----------------
with tab_data:
    cols = ["Year", "Month", "Country", "Region", "AttackType", "Target",
            "Weapon", "Group", "Killed", "Wounded"]
    st.dataframe(fdf[cols].head(1000), use_container_width=True)
    st.download_button(
        "⬇️ Download filtered data (CSV)",
        fdf[cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_terrorism_data.csv",
        mime="text/csv",
    )
    # ============================================================
# ============================================================
# STEP 20: DYNAMIC MACHINE LEARNING EVALUATION
# ============================================================

st.divider()
# ============================================================
# PREPARE DATA FOR RANDOM FOREST CLASSIFICATION
# ============================================================

from sklearn.preprocessing import OrdinalEncoder

ml_features = [
    "Year",
    "Month",
    "Country",
    "Region",
    "Target",
    "Weapon",
]

ml_target = "AttackType"

ml_df = df[ml_features + [ml_target]].copy()

# Remove rows without a target
ml_df = ml_df[
    ml_df[ml_target].notna()
    & (ml_df[ml_target] != "Unknown")
].copy()

# Fixed 80/20 split
train_index, test_index = train_test_split(
    ml_df.index,
    test_size=0.20,
    random_state=42,
    stratify=ml_df[ml_target],
)

train_df = ml_df.loc[train_index].copy()
test_df = ml_df.loc[test_index].copy()

categorical_features = [
    "Country",
    "Region",
    "Target",
    "Weapon",
]

numeric_features = [
    "Year",
    "Month",
]

# ------------------------------------------------------------
# Encode categorical columns
# ------------------------------------------------------------

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
)

train_df[categorical_features] = encoder.fit_transform(
    train_df[categorical_features]
)

test_df[categorical_features] = encoder.transform(
    test_df[categorical_features]
)

# Make numeric columns safe
for column in numeric_features:
    train_df[column] = pd.to_numeric(
        train_df[column],
        errors="coerce",
    ).fillna(-1)

    test_df[column] = pd.to_numeric(
        test_df[column],
        errors="coerce",
    ).fillna(-1)

X_train = train_df[ml_features]
y_train = train_df[ml_target]

X_test = test_df[ml_features]
y_test = test_df[ml_target]

# ------------------------------------------------------------
# Train Random Forest
# ------------------------------------------------------------

@st.cache_resource
def train_random_forest(X_train, y_train):

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    return model


model = train_random_forest(
    X_train,
    y_train,
)

# ============================================================
# EVALUATE ONLY RECORDS MATCHING CURRENT DASHBOARD FILTERS
# ============================================================

ml_filter_mask = (
    df["Year"].between(year_range[0], year_range[1])
    & df["Region"].isin(sel_regions)
    & df["AttackType"].isin(sel_attacks)
)

if sel_countries:
    ml_filter_mask &= df["Country"].isin(sel_countries)

filtered_indices = df.index[ml_filter_mask]

selected_test_index = test_df.index.intersection(
    filtered_indices
)

if len(selected_test_index) == 0:

    st.warning(
        "No held-out test records match the current filters."
    )

else:

    filtered_X_test = test_df.loc[
        selected_test_index,
        ml_features,
    ]

    filtered_y_test = test_df.loc[
        selected_test_index,
        ml_target,
    ]

    predictions = model.predict(
        filtered_X_test
    )

    accuracy = accuracy_score(
        filtered_y_test,
        predictions,
    )

    weighted_f1 = f1_score(
        filtered_y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    st.subheader(
        "Results for Current Dashboard Selection"
    )

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Test records",
        f"{len(selected_test_index):,}",
    )

    m2.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%",
    )

    m3.metric(
        "Weighted F1 Score",
        f"{weighted_f1:.2f}",
    )

    st.caption(
        "Metrics are calculated only on held-out test records "
        "matching the current dashboard filters."
    )