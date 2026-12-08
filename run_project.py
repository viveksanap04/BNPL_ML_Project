
"""
BNPL Repayment Prediction Project

Run the complete project using:

    python run_project.py

This program:
1. Loads and understands the dataset.
2. Cleans the data.
3. Creates EDA charts.
4. Trains four machine learning models.
5. Compares their performance.
6. Tunes the best model.
7. Evaluates and saves the final model.
8. Generates a PDF report.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline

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

from src.preprocessing import (
    load_dataset,
    get_feature_columns,
    build_preprocessor
)

from src.prediction import predict_repayment_status


# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent

RAW_DATA = PROJECT_FOLDER / "dataset/raw/bnpl_dataset.csv"
CLEAN_DATA = PROJECT_FOLDER / "dataset/processed/bnpl_cleaned.csv"

MODEL_FOLDER = PROJECT_FOLDER / "models"
REPORT_FOLDER = PROJECT_FOLDER / "reports"

TARGET = "Repayment_Status"
RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. CREATE PROJECT FOLDERS
# --------------------------------------------------

def create_folders():

    """Create folders for models, cleaned data and reports."""

    folders = [
        PROJECT_FOLDER / "dataset/processed",
        MODEL_FOLDER,
        REPORT_FOLDER
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)

    print("Project folders are ready.")


# --------------------------------------------------
# 3. LOAD AND UNDERSTAND DATA
# --------------------------------------------------

def understand_data():

    """Load the dataset and display basic information."""

    if not RAW_DATA.exists():
        raise FileNotFoundError(
            "Dataset not found. Please place bnpl_dataset.csv "
            "inside dataset/raw/"
        )

    data = load_dataset(RAW_DATA)

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    print("\n========== DATASET INFORMATION ==========")

    print("\nDataset shape:")
    print(data.shape)

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nDuplicate records:")
    print(data.duplicated().sum())

    print("\nRepayment status distribution:")
    print(data[TARGET].value_counts())

    print("\nStatistical summary:")
    print(data.describe(include="all").transpose())

    return data


# --------------------------------------------------
# 4. CLEAN DATA
# --------------------------------------------------

def clean_data(data):

    """Remove duplicate records and save the cleaned dataset."""

    print("\n========== DATA CLEANING ==========")

    # Work on a copy to keep the original dataset unchanged.
    data = data.copy()

    # Remove exact duplicate records.
    duplicate_count = data.duplicated().sum()

    data = data.drop_duplicates().copy()

    print(f"Removed duplicate records: {duplicate_count}")

    # Every training record needs a repayment status.
    if data[TARGET].isnull().any():
        raise ValueError(
            "Repayment_Status contains missing values. "
            "Please review the missing target labels."
        )

    # Check unusual numeric values without automatically deleting them.
    numeric_columns = data.select_dtypes(include=np.number).columns

    print("\nChecking unusual numeric values:")

    for column in numeric_columns:

        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        unusual_values = (
            (data[column] < lower_limit) |
            (data[column] > upper_limit)
        ).sum()

        print(f"{column}: {unusual_values} unusual values")

    # Save the cleaned working dataset.
    data.to_csv(CLEAN_DATA, index=False)

    print(f"\nCleaned dataset saved: {CLEAN_DATA}")

    return data


# --------------------------------------------------
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# --------------------------------------------------

def perform_eda(data):

    """Create charts to understand the dataset."""

    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    # Chart 1: Repayment status distribution.
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=data,
        x=TARGET,
        order=data[TARGET].value_counts().index
    )

    plt.title("Repayment Status Distribution")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(REPORT_FOLDER / "target_distribution.png")
    plt.close()

    # Chart 2: Purchase amount distribution.
    if "Purchase_Amount" in data.columns:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=data,
            x="Purchase_Amount",
            kde=True
        )

        plt.title("Purchase Amount Distribution")
        plt.tight_layout()

        plt.savefig(REPORT_FOLDER / "numeric_distributions.png")
        plt.close()

    # Chart 3: Numeric features compared with repayment status.
    numeric_columns = [
        col for col in ["Purchase_Amount", "Credit_Score"]
        if col in data.columns
    ]

    if numeric_columns:

        fig, axes = plt.subplots(
            1,
            len(numeric_columns),
            figsize=(6 * len(numeric_columns), 5)
        )

        if len(numeric_columns) == 1:
            axes = [axes]

        for axis, column in zip(axes, numeric_columns):

            sns.boxplot(
                data=data,
                x=TARGET,
                y=column,
                ax=axis
            )

            axis.set_title(f"{column} vs Repayment Status")
            axis.tick_params(axis="x", rotation=15)

        plt.tight_layout()
        plt.savefig(REPORT_FOLDER / "numeric_by_repayment_status.png")
        plt.close()

    # Chart 4: Categorical features and repayment outcomes.
    categorical_columns = [
        col for col in ["Purchase_Category", "BNPL_Provider"]
        if col in data.columns
    ]

    if categorical_columns:

        fig, axes = plt.subplots(
            1,
            len(categorical_columns),
            figsize=(7 * len(categorical_columns), 5)
        )

        if len(categorical_columns) == 1:
            axes = [axes]

        for axis, column in zip(axes, categorical_columns):

            outcome_data = pd.crosstab(
                data[column],
                data[TARGET],
                normalize="index"
            )

            outcome_data.plot(
                kind="bar",
                stacked=True,
                ax=axis
            )

            axis.set_title(f"Repayment Outcomes by {column}")
            axis.set_ylabel("Percentage")
            axis.tick_params(axis="x", rotation=30)

        plt.tight_layout()
        plt.savefig(REPORT_FOLDER / "categorical_distributions.png")
        plt.close()

    print("EDA charts created successfully.")


# --------------------------------------------------
# 6. PREPARE DATA FOR MACHINE LEARNING
# --------------------------------------------------

def prepare_data(data):

    """Separate input features and target, then split the dataset."""

    print("\n========== DATA PREPARATION ==========")

    # Input features are the columns used to make predictions.
    feature_columns = get_feature_columns(data)

    X = data[feature_columns]

    # Target is what the model needs to predict.
    y = data[TARGET]

    if y.nunique() < 2:
        raise ValueError("At least two repayment classes are required.")

    # Identify numerical and categorical columns.
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numeric_columns
    ]

    # Keep 80% for training and 20% for final testing.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Input features: {len(feature_columns)}")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_columns,
        categorical_columns
    )


# --------------------------------------------------
# 7. CREATE MACHINE LEARNING PIPELINE
# --------------------------------------------------

def create_pipeline(model, numeric_columns, categorical_columns):

    """Combine data preprocessing and the ML model."""

    preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    return pipeline


# --------------------------------------------------
# 8. EVALUATE MODEL PERFORMANCE
# --------------------------------------------------

def evaluate_model(name, actual, predicted, probabilities, classes):

    """Calculate important classification metrics."""

    return {
        "Model": name,

        "Accuracy": accuracy_score(actual, predicted),

        "Precision": precision_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        ),

        "Recall": recall_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        ),

        "Macro F1": f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        ),

        "Weighted F1": f1_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            actual,
            probabilities,
            labels=classes,
            multi_class="ovr",
            average="macro"
        )
    }


# --------------------------------------------------
# 9. TRAIN AND COMPARE MODELS
# --------------------------------------------------

def train_models(
    X_train,
    X_test,
    y_train,
    y_test,
    numeric_columns,
    categorical_columns
):

    print("\n========== MODEL TRAINING ==========")

    # Four different algorithms for comparison.
    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=120,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    results = []
    cv_scores = {}

    classes = np.unique(y_train)

    for name, model in models.items():

        print(f"\nTraining {name}...")

        pipeline = create_pipeline(
            model,
            numeric_columns,
            categorical_columns
        )

        # Cross-validation checks performance across training folds.
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=3,
            scoring="f1_macro",
            n_jobs=1
        )

        cv_scores[name] = scores.mean()

        # Train on the complete training set.
        pipeline.fit(X_train, y_train)

        # Predict repayment status for unseen test records.
        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)

        results.append(
            evaluate_model(
                name,
                y_test,
                predictions,
                probabilities,
                pipeline.classes_
            )
        )

        print(f"Cross-validation Macro F1: {scores.mean():.3f}")

    # Display and save the comparison.
    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="Macro F1",
        ascending=False
    )

    comparison.to_csv(
        REPORT_FOLDER / "model_comparison.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False))

    # Select the model based on training cross-validation only.
    best_model_name = max(cv_scores, key=cv_scores.get)

    print(f"\nBest model selected: {best_model_name}")

    return models, comparison, best_model_name


# --------------------------------------------------
# 10. IMPROVE THE BEST MODEL USING HYPERPARAMETERS
# --------------------------------------------------

def tune_best_model(
    models,
    best_model_name,
    X_train,
    y_train,
    numeric_columns,
    categorical_columns
):

    print("\n========== HYPERPARAMETER TUNING ==========")

    # Try a few settings to improve the selected model.
    parameters = {

        "Logistic Regression": {
            "classifier__C": [0.1, 1.0, 3.0]
        },

        "Decision Tree": {
            "classifier__max_depth": [None, 8, 16, 24],
            "classifier__min_samples_leaf": [1, 5, 10]
        },

        "Random Forest": {
            "classifier__max_depth": [None, 16, 24],
            "classifier__min_samples_leaf": [1, 3, 5],
            "classifier__max_features": ["sqrt", 0.7]
        },

        "Extra Trees": {
            "classifier__max_depth": [None, 16, 24],
            "classifier__min_samples_leaf": [1, 3, 5],
            "classifier__max_features": ["sqrt", 0.7]
        }
    }

    pipeline = create_pipeline(
        models[best_model_name],
        numeric_columns,
        categorical_columns
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters[best_model_name],
        n_iter=4,
        scoring="f1_macro",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1
    )

    search.fit(X_train, y_train)

    print("\nBest cross-validation score:")
    print(search.best_score_)

    print("\nBest parameters:")
    print(search.best_params_)

    return search.best_estimator_


# --------------------------------------------------
# 11. CREATE EVALUATION CHARTS
# --------------------------------------------------

def create_evaluation_charts(actual, predicted, probabilities, classes, comparison):

    print("\n========== CREATING EVALUATION CHARTS ==========")

    # Confusion matrix: compares actual and predicted classes.
    plt.figure(figsize=(8, 6))

    sns.heatmap(
        confusion_matrix(actual, predicted, labels=classes),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Status")
    plt.ylabel("Actual Status")
    plt.tight_layout()

    plt.savefig(REPORT_FOLDER / "confusion_matrix.png")
    plt.close()

    # ROC curves: show how well the model separates each class.
    plt.figure(figsize=(8, 6))

    for index, label in enumerate(classes):

        actual_class = (np.asarray(actual) == label).astype(int)

        fpr, tpr, _ = roc_curve(
            actual_class,
            probabilities[:, index]
        )

        auc_score = roc_auc_score(
            actual_class,
            probabilities[:, index]
        )

        plt.plot(
            fpr,
            tpr,
            label=f"{label} (AUC: {auc_score:.2f})"
        )

    plt.plot([0, 1], [0, 1], "--", color="gray")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(REPORT_FOLDER / "roc_curves.png")
    plt.close()

    # Compare all baseline models and the tuned model.
    plt.figure(figsize=(10, 6))

    comparison.set_index("Model")[
        ["Accuracy", "Macro F1", "Weighted F1"]
    ].plot(kind="bar", ax=plt.gca())

    plt.title("Machine Learning Model Comparison")
    plt.ylabel("Performance Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(REPORT_FOLDER / "model_comparison.png")
    plt.close()

    print("Evaluation charts saved.")


# --------------------------------------------------
# 12. SAVE FINAL MODEL
# --------------------------------------------------

def save_model(final_model):

    """Save the trained model and preprocessing pipeline."""

    model_path = MODEL_FOLDER / "best_model.pkl"

    preprocessing_path = MODEL_FOLDER / "preprocessing_pipeline.pkl"

    # Save the complete pipeline for future predictions.
    joblib.dump(final_model, model_path)

    # Save preprocessing separately for reference.
    joblib.dump(
        final_model.named_steps["preprocessor"],
        preprocessing_path
    )

    print("\nModel saved successfully.")
    print(f"Model: {model_path}")
    print(f"Preprocessor: {preprocessing_path}")

    return model_path


# --------------------------------------------------
# 13. GENERATE PDF REPORT
# --------------------------------------------------

def create_pdf_report(data, comparison, final_metrics):

    """Create a simple PDF report containing results and charts."""

    from matplotlib.backends.backend_pdf import PdfPages

    report_path = REPORT_FOLDER / "eda_report.pdf"

    with PdfPages(report_path) as pdf:

        # First page: dataset and model summary.
        fig, axis = plt.subplots(figsize=(8.27, 11.69))

        axis.axis("off")

        report_text = [
            "BNPL REPAYMENT PREDICTION REPORT",
            "",
            f"Dataset records: {len(data)}",
            f"Dataset columns: {data.shape[1]}",
            f"Missing values: {data.isnull().sum().sum()}",
            f"Duplicate records: {data.duplicated().sum()}",
            "",
            "REPAYMENT STATUS COUNTS"
        ]

        for label, count in data[TARGET].value_counts().items():
            report_text.append(f"{label}: {count}")

        report_text.extend([
            "",
            "FINAL MODEL PERFORMANCE",
            f"Accuracy: {final_metrics['Accuracy']:.3f}",
            f"Precision: {final_metrics['Precision']:.3f}",
            f"Recall: {final_metrics['Recall']:.3f}",
            f"Macro F1: {final_metrics['Macro F1']:.3f}",
            f"Weighted F1: {final_metrics['Weighted F1']:.3f}",
            f"ROC-AUC: {final_metrics['ROC-AUC']:.3f}",
            "",
            "These predictions are estimates for an academic project."
        ])

        axis.text(
            0.08,
            0.95,
            "\n".join(report_text),
            va="top",
            fontsize=12,
            family="monospace"
        )

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Add the saved charts to the PDF.
        chart_names = [
            "target_distribution.png",
            "numeric_distributions.png",
            "numeric_by_repayment_status.png",
            "categorical_distributions.png",
            "model_comparison.png",
            "confusion_matrix.png",
            "roc_curves.png"
        ]

        for chart in chart_names:

            chart_path = REPORT_FOLDER / chart

            if chart_path.exists():

                image = plt.imread(chart_path)

                fig, axis = plt.subplots(figsize=(11, 8))

                axis.imshow(image)
                axis.axis("off")
                axis.set_title(chart.replace("_", " ").replace(".png", "").title())

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)

    print(f"\nPDF report created: {report_path}")


# --------------------------------------------------
# 14. MAIN PROJECT EXECUTION
# --------------------------------------------------

def main():

    print("\n========================================")
    print(" BNPL REPAYMENT STATUS PREDICTION")
    print("========================================")

    # Step 1: Prepare folders.
    create_folders()

    # Step 2: Load and understand the original data.
    data = understand_data()

    # Step 3: Clean the dataset.
    data = clean_data(data)

    # Step 4: Understand the data visually.
    perform_eda(data)

    # Step 5: Prepare training and testing data.
    (
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_columns,
        categorical_columns
    ) = prepare_data(data)

    # Step 6: Train and compare four ML algorithms.
    models, comparison, best_model_name = train_models(
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_columns,
        categorical_columns
    )

    # Step 7: Tune the selected model.
    final_model = tune_best_model(
        models,
        best_model_name,
        X_train,
        y_train,
        numeric_columns,
        categorical_columns
    )

    # Step 8: Evaluate the final model on unseen test records.
    predictions = final_model.predict(X_test)

    probabilities = final_model.predict_proba(X_test)

    classes = final_model.classes_

    final_metrics = evaluate_model(
        "Tuned " + best_model_name,
        y_test,
        predictions,
        probabilities,
        classes
    )

    print("\n========== FINAL MODEL RESULTS ==========")

    for metric, value in final_metrics.items():

        if metric != "Model":
            print(f"{metric}: {value:.3f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Add the tuned model to the comparison report.
    comparison = pd.concat(
        [comparison, pd.DataFrame([final_metrics])],
        ignore_index=True
    )

    comparison.to_csv(
        REPORT_FOLDER / "model_comparison.csv",
        index=False
    )

    # Step 9: Create final evaluation charts.
    create_evaluation_charts(
        y_test,
        predictions,
        probabilities,
        classes,
        comparison
    )

    # Step 10: Save the final trained model.
    model_path = save_model(final_model)

    # Step 11: Create the PDF report.
    create_pdf_report(data, comparison, final_metrics)

    # Step 12: Test the saved model using real test records.
    print("\n========== SAMPLE PREDICTIONS ==========")

    sample_data = X_test.head(3)

    sample_predictions = predict_repayment_status(
        sample_data,
        model_path
    )

    print(sample_predictions)

    print("\n========================================")
    print(" PROJECT COMPLETED SUCCESSFULLY!")
    print("========================================")

    print(f"\nSelected algorithm: {best_model_name}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Target classes: {list(classes)}")
    print(f"Project location: {PROJECT_FOLDER}")


# Start the project.
if __name__ == "__main__":
    main()
