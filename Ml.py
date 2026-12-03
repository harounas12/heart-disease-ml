import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler

# ---------------------------------------------------------
# 1. Load Data & Standardize Column Names
# ---------------------------------------------------------
df = pd.read_csv("heart_disease.csv")

df.columns = (
    df.columns.str.strip()
    .str.replace(" ", "_", regex=False)
    .str.replace("__", "_", regex=False)
)

# ---------------------------------------------------------
# 2. Binary Encoding & Domain Consistency Rules
# ---------------------------------------------------------
binary_mappings = {
    "Gender": {"Male": 1, "Female": 0},
    "prevalentStroke": {"yes": 1, "no": 0, "Yes": 1, "No": 0},
    "Heart_stroke": {"yes": 1, "no": 0, "Yes": 1, "No": 0},
}

for col, mapping in binary_mappings.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

df.loc[df["currentSmoker"] == 0, "cigsPerDay"] = 0.0


# ---------------------------------------------------------
# 3. Presentation Data Extraction Helper
# ---------------------------------------------------------
def extract_presentation_insights(data: pd.DataFrame, target: str = "Heart_stroke") -> None:
    """Print key dataset statistics and subgroup risk rates for presentation slides."""
    n_rows, n_cols = data.shape
    pos_count = int(data[target].sum())
    pos_rate = data[target].mean() * 100

    print("=== PRESENTATION DATASET SUMMARY ===")
    print(f"Rows: {n_rows:,} | Total Columns: {n_cols} (Features: {n_cols - 1})")
    print(f"Positive Cases ({target}=1): {pos_count} ({pos_rate:.2f}%) | Negative: {n_rows - pos_count} ({100 - pos_rate:.2f}%)")

    missing = data.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing Values (Count & %):")
    for col_name, cnt in missing.items():
        print(f"  - {col_name:16s}: {cnt:3d} ({cnt / n_rows * 100:.2f}%)")

    age_bins = pd.cut(
        data["age"],
        bins=[30, 45, 55, 65, 75],
        labels=["32-45", "46-55", "56-65", "66-70"],
    )
    age_summary = (
        data.groupby(age_bins, observed=False)[target]
        .agg(count="count", stroke_rate=lambda s: round(s.mean() * 100, 2))
    )
    print("\nObserved Stroke Rate by Age Group:")
    print(age_summary.to_string())

    hyp_summary = (
        data.groupby("prevalentHyp")[target]
        .agg(count="count", stroke_rate=lambda s: round(s.mean() * 100, 2))
    )
    print("\nObserved Stroke Rate by Hypertension (prevalentHyp):")
    print(hyp_summary.to_string())


extract_presentation_insights(df, target="Heart_stroke")

# ---------------------------------------------------------
# 4. Train-Test Split
# ---------------------------------------------------------
target_col = "Heart_stroke"
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


# ---------------------------------------------------------
# 5. Domain Feature Engineering & Preprocessing
# ---------------------------------------------------------
class CardioFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if {"sysBP", "diaBP"}.issubset(X.columns):
            X["pulsePressure"] = X["sysBP"] - X["diaBP"]
            X["mapBP"] = X["diaBP"] + (X["sysBP"] - X["diaBP"]) / 3.0
        if {"age", "cigsPerDay"}.issubset(X.columns):
            X["age_x_cigs"] = X["age"] * X["cigsPerDay"]
        if {"age", "sysBP"}.issubset(X.columns):
            X["age_x_sysBP"] = X["age"] * X["sysBP"]

        for col in ["glucose", "BPMeds", "totChol", "BMI"]:
            if col in X.columns:
                X[f"{col}_missing"] = X[col].isna().astype(int)
        return X


numeric_features = [
    "age",
    "cigsPerDay",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
    "pulsePressure",
    "mapBP",
    "age_x_cigs",
    "age_x_sysBP",
]
ordinal_features = ["education"]
education_order = [["uneducated", "primaryschool", "graduate", "postgraduate"]]
binary_features = [
    "Gender",
    "currentSmoker",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
]
missing_indicators = [
    "glucose_missing",
    "BPMeds_missing",
    "totChol_missing",
    "BMI_missing",
]

numeric_transformer = Pipeline(
    steps=[
        ("pre_scale", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=7, weights="distance")),
        ("scaler", RobustScaler()),
    ]
)

ordinal_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                categories=education_order,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ]
)

binary_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("ord", ordinal_transformer, ordinal_features),
        ("bin", binary_transformer, binary_features),
        ("miss", "passthrough", missing_indicators),
    ]
)

# ---------------------------------------------------------
# 6. Base Model + Probability Calibration
# ---------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_pipeline = Pipeline(
    steps=[
        ("features", CardioFeatureEngineer()),
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                C=0.1,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)

calibrated_model = CalibratedClassifierCV(
    estimator=base_pipeline,
    method="sigmoid",
    cv=cv,
)

oof_cal_proba = cross_val_predict(
    calibrated_model, X_train, y_train, cv=cv, method="predict_proba"
)[:, 1]

thresholds = np.linspace(0.10, 0.60, 101)
best_thresh = max(
    thresholds, key=lambda t: f1_score(y_train, (oof_cal_proba >= t).astype(int))
)

calibrated_model.fit(X_train, y_train)

# Extract top model coefficients from the fitted base pipeline for presentation talking points
fitted_base = calibrated_model.calibrated_classifiers_[0].estimator
X_tr_fe = fitted_base.named_steps["features"].transform(X_train)
X_tr_proc = fitted_base.named_steps["preprocessor"].transform(X_tr_fe)
coef_values = fitted_base.named_steps["classifier"].coef_[0]
feature_names = numeric_features + ordinal_features + binary_features + missing_indicators

drivers_df = (
    pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coef_values,
            "abs_impact": np.abs(coef_values),
        }
    )
    .sort_values("abs_impact", ascending=False)
    .drop(columns=["abs_impact"])
)

print("\n=== TOP MODEL DRIVERS (LOG-ODDS WEIGHTS) ===")
print(drivers_df.head(8).to_string(index=False))

# ---------------------------------------------------------
# 7. Evaluate Probabilities & Risk Prediction Helper
# ---------------------------------------------------------
test_proba = calibrated_model.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= best_thresh).astype(int)

print(f"\nCalibrated Threshold: {best_thresh:.2f}")
print(f"Test ROC-AUC:         {roc_auc_score(y_test, test_proba):.4f}")
print(f"Test PR-AUC:          {average_precision_score(y_test, test_proba):.4f}")
print(f"Test Brier Score:     {brier_score_loss(y_test, test_proba):.4f}")
print(
    classification_report(
        y_test, test_pred, target_names=["No Stroke", "Stroke"], digits=3
    )
)


def predict_patient_risk(model, patient_df: pd.DataFrame) -> pd.DataFrame:
    """Return calibrated stroke risk probability, percentage, and risk tier."""
    probs = model.predict_proba(patient_df)[:, 1]
    tiers = pd.cut(
        probs,
        bins=[-0.01, 0.15, 0.30, 1.01],
        labels=["Low Risk", "Moderate Risk", "High Risk"],
    )
    return pd.DataFrame(
        {
            "risk_probability": np.round(probs, 4),
            "risk_percent": np.round(probs * 100, 1),
            "risk_tier": tiers.astype(str),
        },
        index=patient_df.index,
    )


print("\nSample Risk Predictions:")
print(predict_patient_risk(calibrated_model, X_test.head(5)))