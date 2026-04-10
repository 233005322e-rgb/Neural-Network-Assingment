# Bank Term Deposit Subscription Prediction

A Logistic Regression model that predicts whether a bank client will subscribe to a term deposit based on marketing campaign data.

---

## Dataset

- Source: [Bank Marketing Dataset – UCI / Kaggle](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset)
- File: `bank-full.csv` (semicolon separated)
- Target column: `y` → `yes` (subscribed) / `no` (not subscribed)

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

> Run on **Google Colab**

---

## How to Run

1. Upload `Archive.zip` to Google Drive under `My Drive/ml Assingment/`
2. Make sure `bank-full.csv` is available at `/content/bank_data/bank-data/`
3. Open the `.py` file in Google Colab and run all cells

---

## Project Workflow

| Step | Description |
|---|---|
| 1 | Load and explore dataset |
| 2 | Visualize class distribution and age/education plots |
| 3 | Encode categorical features using LabelEncoder |
| 4 | Plot correlation heatmap |
| 5 | Split data (80% train / 20% test) |
| 6 | Scale features using StandardScaler |
| 7 | Train Logistic Regression model |
| 8 | Evaluate with accuracy, classification report, confusion matrix, ROC curve |

---

## Model

- **Algorithm:** Logistic Regression
- **Max Iterations:** 1000
- **Scaling:** StandardScaler
- **Train/Test Split:** 80/20 with stratification

---

## Output Plots

| Plot | Description |
|---|---|
| Bar chart | Subscription class distribution |
| Histogram | Age distribution by outcome |
| Bar chart | Education level vs subscription |
| Heatmap | Feature correlation matrix |
| Confusion Matrix | Actual vs predicted labels |
| ROC Curve | AUC score visualization |
| Bar chart | Feature importance (coefficients) |
