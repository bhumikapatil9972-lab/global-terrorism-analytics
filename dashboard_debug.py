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
with tab_map:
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
    st.subheader("Pattern analysis")
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        st.markdown("**Country clustering (K-Means)** groups countries with similar incident "
                    "volume and casualty profiles.")

        agg = fdf.groupby("Country").agg(
            Incidents=("Year", "size"),
            Killed=("Killed", "sum"),
            Wounded=("Wounded", "sum"),
        )
        agg["AvgCasualties"] = (agg["Killed"] + agg["Wounded"]) / agg["Incidents"]

        if len(agg) < 4:
            st.info("Not enough countries in the current selection to cluster. Widen the filters.")
        else:
            k = st.slider("Number of clusters", 2, min(8, len(agg) - 1), 4)
            X = StandardScaler().fit_transform(agg[["Incidents", "Killed", "Wounded", "AvgCasualties"]])
            agg["Cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X).astype(str)
            agg = agg.reset_index()

            fig = px.scatter(
                agg, x="Incidents", y="Killed", color="Cluster",
                size="AvgCasualties", hover_name="Country",
                log_x=True, log_y=True, title="Country clusters",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(agg.sort_values("Incidents", ascending=False), use_container_width=True)
    except ImportError:
        st.info("scikit-learn is not installed. Run `pip install scikit-learn` in the terminal "
                "to enable the ML section.")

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