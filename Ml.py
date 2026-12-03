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
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler


def load_and_clean_data(csv_path: str = "heart_disease.csv") -> pd.DataFrame:
    """Load dataset, normalize column names, and map binary/smoking fields."""
    data = pd.read_csv(csv_path)

    data.columns = (
        data.columns.str.strip()
        .str.replace(" ", "_", regex=False)
        .str.replace("__", "_", regex=False)
    )

    binary_mappings = {
        "Gender": {"Male": 1, "Female": 0},
        "prevalentStroke": {"yes": 1, "no": 0, "Yes": 1, "No": 0},
        "Heart_stroke": {"yes": 1, "no": 0, "Yes": 1, "No": 0},
    }

    for col, mapping in binary_mappings.items():
        if col in data.columns:
            mapped = data[col].map(mapping)
            # Keep already-numeric values (e.g., 0/1) if not matched by string map
            data[col] = mapped.where(mapped.notna(), data[col])

    if {"currentSmoker", "cigsPerDay"}.issubset(data.columns):
        non_smoker_mask = data["currentSmoker"] == 0
        data.loc[non_smoker_mask, "cigsPerDay"] = 0.0

    return data


def extract_presentation_insights(data: pd.DataFrame, target: str = "Heart_stroke") -> None:
    """Print key dataset statistics and subgroup risk rates for presentation slides."""
    n_rows, n_cols = data.shape
    pos_count = int(data[target].sum())
    pos_rate = data[target].mean() * 100

    print("=== PRESENTATION DATASET SUMMARY ===")
    print(
        f"Rows: {n_rows:,} | Total Columns: {n_cols} (Features: {n_cols - 1}) | "
        f"Target: {target}"
    )
    print(
        f"Positive Cases ({target}=1): {pos_count} ({pos_rate:.2f}%) | "
        f"Negative: {n_rows - pos_count} ({100 - pos_rate:.2f}%)"
    )

    missing = data.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    print("\nMissing Values (Count & %):")
    for col_name, cnt in missing.items():
        print(f"  - {col_name:16s}: {cnt:3d} ({cnt / n_rows * 100:.2f}%)")

    if "age" in data.columns:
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

    if "prevalentHyp" in data.columns:
        hyp_summary = (
            data.groupby("prevalentHyp")[target]
            .agg(count="count", stroke_rate=lambda s: round(s.mean() * 100, 2))
        )
        print("\nObserved Stroke Rate by Hypertension (prevalentHyp):")
        print(hyp_summary.to_string())


class CardioFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create hemodynamic, interaction, and missing-indicator features."""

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


def build_preprocessor() -> ColumnTransformer:
    """Build type-specific imputation, scaling, and encoding transformer."""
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

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("ord", ordinal_transformer, ordinal_features),
            ("bin", binary_transformer, binary_features),
            ("miss", "passthrough", missing_indicators),
        ],
        remainder="drop",
    )


def build_calibrated_pipeline(cv: StratifiedKFold) -> CalibratedClassifierCV:
    """Create pipeline with feature engineering, preprocessing, logistic regression, and calibration."""
    base_pipeline = Pipeline(
        steps=[
            ("features", CardioFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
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

    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=cv,
    )


def find_best_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Select the decision threshold that maximizes F1 score."""
    thresholds = np.linspace(0.10, 0.60, 101)
    best_thresh = 0.50
    best_f1 = -1.0

    for thresh in thresholds:
        preds = (probabilities >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)

    return best_thresh


def extract_top_drivers(
    calibrated_model: CalibratedClassifierCV,
    X_train: pd.DataFrame,
    top_n: int = 8,
) -> pd.DataFrame:
    """Average log-odds coefficients across calibrated fold estimators."""
    coefs_per_fold = []
    feature_names = None

    for cal_clf in calibrated_model.calibrated_classifiers_:
        est = cal_clf.estimator
        X_fe = est.named_steps["features"].transform(X_train)
        prep = est.named_steps["preprocessor"]
        prep.transform(X_fe)
        if feature_names is None:
            feature_names = prep.get_feature_names_out()
        coefs_per_fold.append(est.named_steps["classifier"].coef_[0])

    mean_coef = np.mean(coefs_per_fold, axis=0)
    drivers_df = pd.DataFrame(
        {
            "feature": feature_names,
            "log_odds": mean_coef,
            "odds_ratio": np.exp(mean_coef),
            "abs_impact": np.abs(mean_coef),
        }
    )

    return (
        drivers_df.sort_values("abs_impact", ascending=False)
        .head(top_n)
        .drop(columns=["abs_impact"])
        .reset_index(drop=True)
    )


def predict_patient_risk(
    model: CalibratedClassifierCV, patient_df: pd.DataFrame
) -> pd.DataFrame:
    """Return calibrated stroke probability, percentage, and risk tier."""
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


def main() -> None:
    target_col = "Heart_stroke"
    df = load_and_clean_data("heart_disease.csv")
    extract_presentation_insights(df, target=target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    calibrated_model = build_calibrated_pipeline(cv=cv)

    oof_proba = cross_val_predict(
        calibrated_model, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    best_thresh = find_best_f1_threshold(y_train, oof_proba)

    calibrated_model.fit(X_train, y_train)

    drivers_df = extract_top_drivers(calibrated_model, X_train, top_n=8)
    print("\n=== TOP MODEL DRIVERS (MEAN LOG-ODDS & ODDS RATIO) ===")
    print(drivers_df.to_string(index=False))

    test_proba = calibrated_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thresh).astype(int)

    print(f"\nCalibrated Threshold (Max F1): {best_thresh:.2f}")
    print(f"Test ROC-AUC:                  {roc_auc_score(y_test, test_proba):.4f}")
    print(f"Test PR-AUC:                   {average_precision_score(y_test, test_proba):.4f}")
    print(f"Test Brier Score:              {brier_score_loss(y_test, test_proba):.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, test_pred))
    print(
        "\nClassification Report:\n"
        + classification_report(
            y_test, test_pred, target_names=["No Stroke", "Stroke"], digits=3
        )
    )

    print("\nSample Risk Predictions:")
    print(predict_patient_risk(calibrated_model, X_test.head(5)))


if __name__ == "__main__":
    main()