"""All machine-learning algorithms for the dashboard live in this one file.

The 4 algorithms used in this project:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Gradient Boosting

HOW TO ADD A NEW ALGORITHM:
  1. Write a function that returns an untrained scikit-learn model.
  2. Add one entry to the ALGORITHMS dictionary at the bottom.
The dashboard picks it up automatically (dropdown + comparison table).
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Column names must match the dashboard (ML_FEATURES in dashboard_v2.py)
CATEGORICAL = ["Country", "Region", "Target", "Weapon"]
NUMERIC = ["Year", "Month"]


# ------------------------------------------------------------
# 1. Logistic Regression
#    A linear model needs numbers on the same scale and cannot treat
#    category codes as "bigger/smaller", so we one-hot encode the
#    categories and scale Year and Month inside a Pipeline.
# ------------------------------------------------------------
def build_logistic_regression():
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(
            max_iter=300,
            class_weight="balanced",
            random_state=42,
        )),
    ])


# ------------------------------------------------------------
# 2. Decision Tree
# ------------------------------------------------------------
def build_decision_tree():
    return DecisionTreeClassifier(
        max_depth=20,
        random_state=42,
        class_weight="balanced",
    )


# ------------------------------------------------------------
# 3. Random Forest
# ------------------------------------------------------------
def build_random_forest():
    return RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )


# ------------------------------------------------------------
# 4. Gradient Boosting
#    Uses scikit-learn's histogram-based gradient boosting, which is
#    the fast version of the same idea (much quicker on 170k+ rows).
# ------------------------------------------------------------
def build_gradient_boosting():
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        random_state=42,
        class_weight="balanced",
    )


# ------------------------------------------------------------
# Register every algorithm here: "Name shown in dropdown": {...}
# ------------------------------------------------------------
ALGORITHMS = {
    "Logistic Regression": {
        "build": build_logistic_regression,
        "description": """
- **Algorithm:** Logistic Regression (a linear model that gives a probability for each attack type)
- **Preparation:** categories are one-hot encoded and Year/Month are scaled
- **Class imbalance:** `class_weight="balanced"`
- **Why it is useful:** simple, fast baseline model; shows how far a straight-line boundary can go
""",
    },
    "Decision Tree": {
        "build": build_decision_tree,
        "description": """
- **Algorithm:** a single Decision Tree (max depth 20 to limit over-fitting)
- **Class imbalance:** `class_weight="balanced"`
- **Why it is useful:** easy to explain, because we can see the exact questions it asks
""",
    },
    "Random Forest": {
        "build": build_random_forest,
        "description": """
- **Algorithm:** Random Forest (100 decision trees, majority vote)
- **Class imbalance:** `class_weight="balanced"`
- **Why it suits this data:** handles mixed features and non-linear patterns with little tuning
""",
    },
    "Gradient Boosting": {
        "build": build_gradient_boosting,
        "description": """
- **Algorithm:** Gradient Boosting (100 small trees built one after another, each fixing the mistakes of the previous ones)
- **Class imbalance:** `class_weight="balanced"`
- **Why it is useful:** often the most accurate of the tree-based methods
""",
    },
}
