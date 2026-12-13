# ============================================
# GLOBAL TERRORISM ML CLASSIFICATION PROJECT
# Step 1: Load and Explore the Dataset
# ============================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

print("=" * 60)
print("GLOBAL TERRORISM ML PROJECT")
print("=" * 60)

# STEP 1: Display the current working directory
print("\nSTEP 1: Checking project folder")

print("Current folder:", os.getcwd())

# STEP 2: Identify the dataset file
print("\nSTEP 2: Checking dataset file")

dataset_file = "globalterrorism.csv"
print("Dataset filename:", repr(dataset_file))
print("File exists:", os.path.exists(dataset_file))
print("Files in folder:", os.listdir())

if not os.path.exists(dataset_file):
    print("\nERROR: Dataset file not found!")
    print("Files available in this folder:")
    print(os.listdir())
    print("\nPlease check the dataset filename.")
    raise SystemExit

file_size = os.path.getsize(dataset_file)

if file_size == 0:
    print("\nERROR: The dataset file is empty!")
    raise SystemExit

print("Dataset found:", dataset_file)
print("File size:", round(file_size / (1024 * 1024), 2), "MB")

# STEP 3: Load the dataset
print("\nSTEP 3: Loading the dataset...")

try:
    df = pd.read_csv(
        dataset_file,
        encoding="latin1",
        low_memory=False
    )

except Exception as e:
    print("ERROR while loading dataset:", e)
    raise SystemExit

print("Dataset loaded successfully!")

# STEP 4: Display dataset dimensions
print("\nSTEP 4: Dataset dimensions")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# STEP 5: Display the first five records
print("\nSTEP 5: First five records")

print(df.head())

# STEP 6: Display column names
print("\nSTEP 6: Dataset column names")

print(df.columns.tolist())

# STEP 7: Display data types
print("\nSTEP 7: Data types")

print(df.dtypes)

# STEP 8: Check missing values
print("\nSTEP 8: Missing values in each column")

print(df.isnull().sum())

# STEP 9: Display basic statistical information
print("\nSTEP 9: Statistical summary")

print(df.describe(include="all").T)

# STEP 10: Check duplicate records
print("\nSTEP 10: Duplicate records")

print("Number of duplicate rows:", df.duplicated().sum())

# STEP 11: Check year distribution
if "iyear" in df.columns:
    print("\nSTEP 11: Attacks recorded by year")

    print(df["iyear"].value_counts().sort_index())

# STEP 12: Check country distribution
if "country_txt" in df.columns:
    print("\nSTEP 12: Top 10 countries by recorded incidents")

    print(df["country_txt"].value_counts().head(10))

# STEP 13: Check attack types
if "attacktype1_txt" in df.columns:
    print("\nSTEP 13: Attack type distribution")

    print(df["attacktype1_txt"].value_counts().head(10))

# STEP 14: Check installed library versions
print("\nSTEP 14: Library versions")

print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)
print("Scikit-learn version:", sklearn.__version__)

# STEP 15: Display a simple visualization
if "iyear" in df.columns:
    print("\nSTEP 15: Creating yearly incident chart")

    yearly_incidents = df["iyear"].value_counts().sort_index()

    plt.figure(figsize=(12, 5))
    yearly_incidents.plot(kind="line")

    plt.title("Recorded Terrorist Incidents by Year")
    plt.xlabel("Year")
    plt.ylabel("Number of Recorded Incidents")
    plt.grid(True)
    plt.tight_layout()

    plt.show()

print("\n" + "=" * 60)
print("DATASET EXPLORATION COMPLETED SUCCESSFULLY!")
print("=" * 60)

# ============================================================
# STEP 16: ADDITIONAL DATA VISUALIZATIONS
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

print("\nSTEP 16: Creating additional visualizations...")

# Load the dataset using the filename already set in main.py


# Clean column names for easier matching
viz_df = pd.read_csv(
    dataset_file,
    encoding="latin1",
    low_memory=False
)

# Match column names without worrying about capitalization
column_lookup = {col.lower(): col for col in viz_df.columns}


def find_column(possible_names):
    """Find the first matching column in the dataset."""
    for name in possible_names:
        if name.lower() in column_lookup:
            return column_lookup[name.lower()]
    return None


def plot_top_categories(column, title, xlabel, filename, top_n=10):
    """Create a bar chart for the most frequent categories."""
    if column is None:
        print(f"Skipping {title}: required column not found.")
        return

    values = viz_df[column].dropna()
    values = values.astype(str).str.strip()
    values = values[~values.isin(["", "nan", "Unknown", "unknown"])]

    counts = values.value_counts().head(top_n)

    if counts.empty:
        print(f"Skipping {title}: no usable data.")
        return

    plt.figure(figsize=(11, 6))
    counts.sort_values().plot(kind="barh")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"Saved chart: {filename}")
    plt.show()
    plt.close()


# 1. Top 10 countries by recorded incidents
country_col = find_column([
    "country_txt", "country", "country_name"
])

plot_top_categories(
    country_col,
    "Top 10 Countries by Recorded Terrorist Incidents",
    "Number of incidents",
    "top_countries.png"
)


# 2. Most common attack types
attack_col = find_column([
    "attacktype1_txt", "attack_type", "attacktype"
])

plot_top_categories(
    attack_col,
    "Most Common Attack Types",
    "Number of incidents",
    "attack_types.png"
)


# 3. Most frequently recorded target types
target_col = find_column([
    "targtype1_txt", "target_type", "targettype"
])

plot_top_categories(
    target_col,
    "Most Frequently Recorded Target Types",
    "Number of incidents",
    "target_types.png"
)


# 4. Incidents by region
region_col = find_column([
    "region_txt", "region", "region_name"
])

plot_top_categories(
    region_col,
    "Recorded Terrorist Incidents by Region",
    "Number of incidents",
    "incidents_by_region.png"
)


# 5. Most common recorded weapon types
weapon_col = find_column([
    "weaptype1_txt", "weapon_type", "weaptype"
])

plot_top_categories(
    weapon_col,
    "Most Common Recorded Weapon Types",
    "Number of incidents",
    "weapon_types.png"
)


# 6. Casualties by year (if the required columns exist)
year_col = find_column(["iyear", "year"])
killed_col = find_column(["nkill", "killed", "deaths"])
wounded_col = find_column(["nwound", "wounded", "injuries"])

if year_col is not None and (
    killed_col is not None or wounded_col is not None
):
    casualty_df = pd.DataFrame()
    casualty_df["Year"] = pd.to_numeric(
        viz_df[year_col], errors="coerce"
    )

    casualty_columns = []

    if killed_col is not None:
        casualty_df["Killed"] = pd.to_numeric(
            viz_df[killed_col], errors="coerce"
        ).fillna(0)
        casualty_columns.append("Killed")

    if wounded_col is not None:
        casualty_df["Wounded"] = pd.to_numeric(
            viz_df[wounded_col], errors="coerce"
        ).fillna(0)
        casualty_columns.append("Wounded")

    casualty_df = casualty_df.dropna(subset=["Year"])

    yearly_casualties = casualty_df.groupby("Year")[
        casualty_columns
    ].sum()

    if not yearly_casualties.empty:
        yearly_casualties.plot(
            figsize=(11, 6),
            marker="o"
        )
        plt.title("Recorded Fatalities and Injuries by Year")
        plt.xlabel("Year")
        plt.ylabel("Recorded count")
        plt.legend(title="Category")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            "casualties_by_year.png",
            dpi=150,
            bbox_inches="tight"
        )
        print("Saved chart: casualties_by_year.png")
        plt.show()
        plt.close()
else:
    print("Skipping casualties chart: year or casualty columns missing.")


print("\nSTEP 16 completed!")
print("Check your project folder for the generated PNG charts.")

# ============================================================
# STEP 17: PREPARE DATA FOR MACHINE LEARNING
# ============================================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

print("\nSTEP 17: Preparing training and testing data...")

# We will classify the historical attack-type category.
required_columns = [
    "iyear",
    "imonth",
    "iday",
    "country",
    "region",
    "targtype1",
    "weaptype1",
    "attacktype1_txt"
]

# Check that required columns exist.
missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("Missing columns:", missing_columns)
    raise SystemExit

# Create a separate ML dataframe.
ml_df = df[required_columns].copy()

# Remove rows where the target is missing.
ml_df = ml_df.dropna(
    subset=["attacktype1_txt"]
)

# Input features
feature_columns = [
    "iyear",
    "imonth",
    "iday",
    "country",
    "region",
    "targtype1",
    "weaptype1"
]

X = ml_df[feature_columns].copy()

# Fill missing feature values.
X = X.fillna(-1)

# Target/output
y = ml_df["attacktype1_txt"].astype(str)

# Convert target labels into numbers.
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 80% training data, 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("\nMachine Learning dataset prepared successfully!")
print("Total usable records:", len(ml_df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of attack-type classes:", len(label_encoder.classes_))

print("\nAttack-type classes:")
for number, name in enumerate(label_encoder.classes_):
    print(number, "=", name)

print("\nSTEP 17 completed successfully!")
# ============================================================
# STEP 18: TRAIN THE MACHINE LEARNING MODEL
# ============================================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("\nSTEP 18: Training the machine learning model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train using only the training data
model.fit(X_train, y_train)

print("Model training completed!")

# Predict using testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nSTEP 18 completed successfully!")
# ============================================================
# STEP 19: EVALUATE THE MACHINE LEARNING MODEL
# ============================================================

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

print("\nSTEP 19: Evaluating the model...")

# Classification report
print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# Display confusion matrix as a chart
plt.figure(figsize=(12, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("Confusion Matrix - Attack Type Classification")
plt.xlabel("Predicted Attack Type")
plt.ylabel("Actual Attack Type")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()
plt.close()

print("\nSaved: confusion_matrix.png")
print("STEP 19 completed successfully!")


