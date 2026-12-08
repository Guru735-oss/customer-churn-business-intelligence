from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

from sklearn.inspection import permutation_importance


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "data" / "processed" /
    "telco_customer_churn_clean.csv"
)

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "machine_learning"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


# ==========================================
# 2. LOAD DATA AND SELECT FEATURES
# ==========================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if not df["churn_flag"].isin([0, 1]).all():
        raise ValueError("Invalid target values.")

    excluded_columns = [
        "customer_id",
        "churn",
        "churn_flag",
        "customer_status",
        "churned_monthly_charges",
        "retained_monthly_charges"
    ]

    X = df.drop(columns=excluded_columns)
    y = df["churn_flag"].astype(int)

    print("\n--- DATASET OVERVIEW ---")
    print(f"Total records: {len(df)}")
    print(f"Input features: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts()}")

    return df, X, y


# ==========================================
# 3. PREPROCESSING PIPELINE
# ==========================================

def create_preprocessor(X):

    numerical_features = (
        X.select_dtypes(include="number")
        .columns.tolist()
    )

    categorical_features = [
        column for column in X.columns
        if column not in numerical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ]
    )

    print("\n--- FEATURE PREPROCESSING ---")
    print("Numerical features:", numerical_features)
    print("Categorical features:", categorical_features)

    return preprocessor


# ==========================================
# 4. DEFINE MACHINE LEARNING MODELS
# ==========================================

def get_models():

    return {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    }


# ==========================================
# 5. CROSS-VALIDATION AND MODEL SELECTION
# ==========================================

def compare_models(X_train, y_train):

    models = get_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    results = []

    print("\n--- MODEL CROSS-VALIDATION ---")

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            (
                "preprocessor",
                create_preprocessor(X_train)
            ),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            error_score="raise"
        )

        result = {"Model": name}

        for metric in scoring:

            result[metric] = float(
                scores[f"test_{metric}"].mean()
            )

        result["roc_auc_std"] = float(
            scores["test_roc_auc"].std()
        )

        results.append(result)

        print(f"Accuracy: {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall: {result['recall']:.4f}")
        print(f"F1 Score: {result['f1']:.4f}")
        print(f"ROC-AUC: {result['roc_auc']:.4f}")

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "roc_auc",
        ascending=False
    ).reset_index(drop=True)

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    best_model_name = comparison.loc[0, "Model"]

    print("\n--- MODEL SELECTION ---")
    print(comparison.round(4).to_string(index=False))
    print(f"\nSelected model: {best_model_name}")

    best_pipeline = Pipeline([
        (
            "preprocessor",
            create_preprocessor(X_train)
        ),
        (
            "classifier",
            models[best_model_name]
        )
    ])

    best_pipeline.fit(X_train, y_train)

    return best_pipeline, best_model_name, comparison


# ==========================================
# 6. FINAL TEST SET EVALUATION
# ==========================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        )
    }

    print("\n--- FINAL TEST SET EVALUATION ---")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    )

    print("\n--- CLASSIFICATION REPORT ---")
    print(report)

    with open(
        REPORT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    with open(
        REPORT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    return predictions, probabilities, metrics


# ==========================================
# 7. SAVE VISUALIZATIONS
# ==========================================

def save_visualizations(
    comparison,
    y_test,
    predictions,
    probabilities
):

    # Chart 1: Model comparison

    plot_data = comparison.melt(
        id_vars="Model",
        value_vars=[
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ],
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=plot_data,
        x="Model",
        y="Score",
        hue="Metric"
    )

    plt.title("Cross-Validation Model Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "01_model_comparison.png",
        dpi=150
    )

    plt.close()

    # Chart 2: Confusion matrix

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Retained", "Churned"],
        yticklabels=["Retained", "Churned"]
    )

    plt.title("Best Model - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "02_confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # Chart 3: ROC curve

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "03_roc_curve.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

def analyze_feature_importance(
    model,
    X_test,
    y_test
):

    print("\n--- FEATURE IMPORTANCE ---")

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": importance.importances_mean,
        "StandardDeviation": importance.importances_std
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance.csv",
        index=False
    )

    print(
        importance_df.head(10)
        .round(4)
        .to_string(index=False)
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df.head(10),
        x="Importance",
        y="Feature"
    )

    plt.title("Top 10 Predictive Features")
    plt.xlabel("Mean ROC-AUC Decrease")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "04_feature_importance.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 9. EXPORT TEST PREDICTIONS
# ==========================================

def export_predictions(
    df,
    X_test,
    y_test,
    predictions,
    probabilities
):

    output = df.loc[
        X_test.index,
        ["customer_id"]
    ].copy()

    output["actual_churn"] = y_test.to_numpy()
    output["predicted_churn"] = predictions

    output["churn_probability"] = (
        probabilities.round(4)
    )

    output["prediction_band"] = pd.cut(
        probabilities,
        bins=[-np.inf, 0.30, 0.60, np.inf],
        labels=["Low", "Medium", "High"]
    )

    output.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    print("\n--- PREDICTIONS EXPORTED ---")
    print(f"Test predictions: {len(output)}")


# ==========================================
# 10. MAIN MACHINE LEARNING PIPELINE
# ==========================================

def main():

    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION PIPELINE")
    print("=" * 60)

    df, X, y = load_data()

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )

    print("\n--- TRAIN-TEST SPLIT ---")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    model, model_name, comparison = compare_models(
        X_train,
        y_train
    )

    predictions, probabilities, metrics = (
        evaluate_model(
            model,
            X_test,
            y_test
        )
    )

    save_visualizations(
        comparison,
        y_test,
        predictions,
        probabilities
    )

    analyze_feature_importance(
        model,
        X_test,
        y_test
    )

    export_predictions(
        df,
        X_test,
        y_test,
        predictions,
        probabilities
    )

    # Save model and preprocessing together

    joblib.dump(
        model,
        MODEL_DIR / "best_churn_model.joblib"
    )

    metadata = {
        "model_name": model_name,
        "selection_metric": "cross_validation_roc_auc",
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "input_features": X.columns.tolist(),
        "random_state": RANDOM_STATE,
        "test_metrics": metrics
    }

    with open(
        MODEL_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\n--- MODEL SAVED ---")
    print(f"Best model: {model_name}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Reports directory: {REPORT_DIR}")

    print("\n" + "=" * 60)
    print("MACHINE LEARNING PIPELINE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()