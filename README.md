# DA5401 Assignment 6 — Imputation via Regression for Missing Data (UCI Credit Card)

This repository contains my submission for **DA5401 Assignment 6**, where I evaluate multiple **missing-data imputation strategies** and their downstream impact on a **Logistic Regression** classifier using the **UCI Credit Card Default Clients** dataset.

The assignment compares simple and model-based imputations under a controlled Missing At Random (MAR) setting, and contrasts them with listwise deletion.

---

## 📂 Repository Contents

- `a6_imputation_via_regression.ipynb` — Main notebook implementing missingness simulation, imputation, modeling, and evaluation
- `UCI_Credit_Card.csv` — Dataset used in the analysis
- `requirements.txt` — Python dependencies
- `README.md` — This file

---

## 👨‍🎓 Author

- **Name**: Mayank Chandak
- **Roll No.**: ME22B224

---

## 📊 Problem Overview

Real-world datasets often contain **missing values** due to data entry errors, collection issues, or privacy constraints. Many ML algorithms cannot train directly on data with missing entries. This assignment:

- Simulates **Missing At Random (MAR)** missingness (≈10%) in selected numerical features
- Applies and compares three imputation strategies plus listwise deletion
- Trains a **Logistic Regression** model on each prepared dataset
- Compares performance using Accuracy, Precision, Recall, and F1-score

---

## ⚙️ Setup & Usage

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Installation Steps

1. Create and activate a virtual environment (recommended):
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook and run:
```bash
jupyter notebook
```
- Open `a6_imputation_via_regression.ipynb`
- Run cells sequentially

### Alternative: Using Conda
```bash
conda create -n da5401-a6 python=3.10 -y
conda activate da5401-a6
pip install -r requirements.txt
jupyter notebook
```

---

## 📁 File Structure

```
assignment-6-mnm-21/
├── a6_imputation_via_regression.ipynb  # Main analysis notebook
├── UCI_Credit_Card.csv                 # Dataset
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

---

## 📋 Dependencies

Key packages (see `requirements.txt`):
- `numpy`, `pandas`
- `scikit-learn`
- `matplotlib`, `seaborn`
- `missingno` (for missingness visualization)
- `jupyter`, `ipykernel`

---

## 🔬 Methodology

### Data Loading
- Load `UCI_Credit_Card.csv` and inspect schema and summary statistics

### Missingness Simulation (MAR)
- Introduce ≈10% missing values into select numeric features: `AGE`, `BILL_AMT1`, `BILL_AMT2`
- Use random sampling with fixed seeds to ensure reproducibility
- Visualize missingness patterns via a binary heatmap

### Imputation Strategies
1. **Median Imputation (Simple, Dataset A)**
   - Replace missing values with per-column medians
   - Strong baseline; robust to outliers

2. **Linear Regression Imputation (Dataset B)**
   - Predict missing `AGE` using a Linear Regression model trained on available numeric features
   - Fill remaining missing entries using a final median sweep to ensure no NaNs remain

3. **Non-Linear Regression Imputation (Dataset C)**
   - Predict missing `AGE` using a `DecisionTreeRegressor` (e.g., `max_depth=5`)
   - Fill remaining missing entries via a final median sweep

4. **Listwise Deletion (Dataset D)**
   - Drop rows with any missing values for a deletion-based baseline

### Modeling & Evaluation
- Split each prepared dataset into train/test (80/20)
- Standardize features (`StandardScaler`)
- Train **Logistic Regression** (`max_iter=1000`)
- Report **Accuracy, Precision, Recall, F1-score** (weighted and per-class)

---

## 🧪 Results Summary (High-Level)

- All approaches achieve similar overall **accuracy (~80%)** on this task
- **Median imputation** provides a strong, simple baseline
- **Linear vs Non-Linear** imputation perform very similarly, with slight edge to non-linear in recall/F1 in some runs
- **Listwise deletion** typically underperforms due to reduced sample size and potential bias from data removal

> Note: Exact numbers depend on random seeds and environment. Re-run the notebook to reproduce.

---

## 💡 Key Insights

1. **Imputation vs Deletion**: Data retention matters — preserving rows through imputation generally outperforms dropping data.
2. **Model-Based Imputation**: When MAR holds, regression imputation can capture inter-feature relationships and slightly improve recall/F1.
3. **Baseline Strength**: Median imputation remains a robust and fast default, especially when relationships are weakly non-linear or noisy.

---

## 🔧 Troubleshooting

1. **Import Errors**
   - Ensure dependencies are installed: `pip install -r requirements.txt`
   - Check Python version (≥3.8)

2. **Missing `missingno`**
   - Install with `pip install missingno` if not included in your environment

3. **Convergence Warnings (Logistic Regression)**
   - Ensure features are standardized
   - Increase `max_iter` (e.g., 2000)

4. **Memory/Performance**
   - Reduce dataset copy operations or disable optional plots when exploring

---

## 📊 Dataset Information

- **Source**: UCI Credit Card Default Clients Dataset
- **Target**: `default.payment.next.month` (binary)
- **Features**: Demographics, payment status, bill amounts, and payment amounts
- **Objective**: Assess how imputation choices affect downstream classification

---

## 📚 References

- Scikit-learn documentation: imputation, linear models, tree models, preprocessing, model evaluation
- Little & Rubin (2002): Statistical Analysis with Missing Data
- UCI Machine Learning Repository: Credit Card Default dataset

---

## ▶️ Reproducibility

- Set seeds as in the notebook for consistent splits and missingness patterns
- Run all cells in order; summary tables will be printed at the end