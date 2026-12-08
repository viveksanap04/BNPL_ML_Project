# BNPL Default and Repayment Status Prediction

## Project overview

This project explores whether transaction details can help classify a
Buy Now, Pay Later (BNPL) transaction as **Paid On Time**, **Late Payment**, or
**Defaulted**. It is an academic classification exercise, not a production
lending or credit decision system.

## Problem statement

Late payments and defaults can create costs and uncertainty for customers and
BNPL providers. This project uses supervised machine learning to study the
repayment labels already present in the dataset. Since there are three labels,
the task is multiclass classification.

## Objectives

- Inspect the real dataset before making assumptions about its contents.
- Prepare a working copy without changing the original CSV.
- Explore the available numeric and category columns.
- Compare simple classification models using a stratified train/test split.
- Choose and tune a model using training-only cross-validation.
- Evaluate the final model on held-out data and try predictions on new rows.

## Dataset information

- **File used:** `dataset/raw/bnpl_dataset.csv`
- **Source:** Kaggle, as identified by the project owner. The Kaggle page,
  author, and dataset URL were not included with the supplied file; add them
  here if you have the exact listing so the source can be cited accurately.
- **Rows and columns:** checked from the actual CSV when the notebooks or
  `run_project.py` are run. The project does not assume the expected size.
- **Target:** `Repayment_Status`
- **Identifier:** `Transaction_ID` is excluded from model training.
- **Target classes:** Paid On Time, Late Payment, and Defaulted (confirmed by
  inspecting the provided CSV).

The project does not add customer history or other fields that are not in the
CSV. Potential outliers are investigated and retained rather than removed
automatically.

## Folder structure

```text
BNPL_ML_Project/
├── dataset/
│   ├── raw/bnpl_dataset.csv
│   └── processed/bnpl_cleaned.csv
├── notebooks/
│   ├── 01_Business_Understanding.ipynb
│   ├── 02_Data_Understanding.ipynb
│   ├── 03_Data_Cleaning.ipynb
│   ├── 04_EDA_Analysis.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Data_Preprocessing.ipynb
│   ├── 07_Model_Building.ipynb
│   ├── 08_Model_Evaluation.ipynb
│   ├── 09_Hyperparameter_Tuning.ipynb
│   └── 10_Final_Prediction.ipynb
├── models/
|   |--best_baseline.pkl
│   ├── best_model.pkl
│   └── preprocessing_pipeline.pkl
├── reports/
│   ├── eda_report.pdf
│   ├── model_comparison.csv
│   └── confusion_matrix.png
├── src/
│   ├── preprocessing.py
│   └── prediction.py
├── run_project.py
├── requirements.txt
└── README.md
```

`run_project.py` is an additional convenience entry point: it runs the full
workflow from one Python file and creates the data, model, and report outputs.
The notebooks provide a step-by-step explanation of the same project.

## Install and run

From a terminal, open this folder and install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the complete workflow from the single Python file:

```powershell
python run_project.py
```

To follow the project as lessons, start Jupyter in this folder and run the ten
notebooks in number order. Notebooks 7 through 10 recreate the same stratified
train/test split with a fixed seed and use the model artifacts from earlier
notebook steps.

## Models and evaluation

The project compares Logistic Regression, Decision Tree, Random Forest, and
Extra Trees. Macro F1 is used for model selection because it gives each
repayment class equal weight. Hyperparameter tuning uses cross-validation on
training data only; the held-out test set is reserved for final evaluation.
The script writes measured results to `reports/model_comparison.csv`, plus a
confusion matrix, ROC curves, and a PDF summary. Use those generated reports
for the actual scores rather than assuming results before the workflow runs.

## Make a prediction

After running the project, provide a pandas DataFrame with the same 11 feature
columns used during training. Leave out `Transaction_ID` and
`Repayment_Status`:

```python
import pandas as pd
from src.prediction import predict_repayment_status

new_records = pd.DataFrame([{
    "Customer_Age": 35,
    "Gender": "Female",
    "Annual_Income": 60000,
    "Credit_Score": 650,
    "Purchase_Category": "Electronics",
    "BNPL_Provider": "Klarna",
    "Purchase_Amount": 400,
    "Device_Type": "Mobile",
    "Connection_Type": "WiFi",
    "Checkout_Time_Seconds": 45,
    "Browser": "Chrome",
}])

print(predict_repayment_status(new_records))
```

The example shows the expected input shape; use values appropriate to your
application and the dataset's categories. Model output is an estimate, not a
guarantee.

## Limitations

- The dataset has no dates, customer repayment history, or installment detail.
- Class imbalance can make the less common outcomes harder to predict.
- The dataset source is identified as Kaggle, but its exact listing citation
  needs to be added when known.
- The model is for learning and should not be used to approve or deny credit.
