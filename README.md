# 🏦 Loan Payback Prediction

> An end-to-end machine learning project for predicting loan default risk using gradient boosting models

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Latest-red.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📊 Project Overview

Built a production-ready loan default prediction system achieving **91.5% AUC** on Kaggle's loan dataset. The project demonstrates a complete ML pipeline from exploratory data analysis through model deployment, with emphasis on feature engineering and model generalization.

### Key Achievements
- 🎯 **91.53% Validation AUC** with minimal overfitting (0.64% train-val gap)
- 📈 **91.50% Public Leaderboard AUC** (Kaggle Competition)
- 🔧 **22 engineered features** from 12 original features
- ⚡ **Perfect generalization** - validation and test performance within 0.03%

---

## 🗂️ Project Structure

```
LoanPaybackPrediction/
├── Data/
│   ├── raw/                    # Original datasets
│   └── processed/              # Preprocessed features
├── Notebooks/
│   ├── EDA.ipynb           # Exploratory Data Analysis
│   └── Modeling.ipynb      # Feature Engineering & Modeling
├── Scripts/
│   ├── feature_engineering.py # Feature creation utilities
│   ├── model_training.py      # Training pipeline
│   └── utils.py               # Helper functions
├── Models/
│   └── best_model.pkl         # Trained XGBoost model (91.53% AUC)
├── Results/
│   ├── final_predictions.csv  # Test set predictions
│   └── *.png                  # Visualizations
└── README.md
```

---

## 🔍 Problem Statement

Predict whether a borrower will pay back their loan based on financial and demographic features. This is a **binary classification problem** with significant class imbalance (20% defaults, 80% paid back).

### Dataset
- **Training samples:** 593,994
- **Test samples:** 254,569
- **Features:** 12 original → 22 engineered
- **Target:** Binary (0 = Default, 1 = Paid Back)

---

## 🛠️ Methodology

### 1. Exploratory Data Analysis (EDA)
- **Statistical Testing:** Confirmed all features statistically significant (p < 0.05)
- **Key Discovery:** Borrowers with poor credit (<600) AND high debt (>0.3) had **72% default rate** vs **5%** for good credit + low debt
- **Class Imbalance:** Identified 80/20 split requiring stratified validation

**Critical Insights:**
- `debt_to_income_ratio`: -33.6% correlation with payback (strongest predictor)
- `credit_score`: +23.5% correlation with payback
- `employment_status`: Unemployed = 92% default, Student = 74% default
- `grade_subgrade`: Perfect ordinal relationship (A: 5% default → F: 38% default)

### 2. Feature Engineering

Created **22 new features** based on domain insights:

#### Interaction Features (9)
```python
# Credit-Debt Interactions (captures 72% vs 5% pattern)
credit_debt_interaction = credit_score * (1 - debt_to_income_ratio)
financial_health_score = credit_score / (debt_to_income_ratio + 0.01)
risk_score = debt_to_income_ratio * (850 - credit_score)

# Loan Affordability
loan_to_income_ratio = loan_amount / annual_income
payment_burden = (loan_amount * interest_rate / 100) / annual_income
```

#### Employment Risk Flags (3)
```python
high_risk_employment = 1 if status in ['Unemployed', 'Student'] else 0
safe_employment = 1 if status in ['Employed', 'Self-employed'] else 0
retired = 1 if status == 'Retired' else 0
```

#### Grade Engineering (4)
```python
grade_letter = extract(grade_subgrade)  # A, B, C, D, E, F
grade_ordinal = map(grade_letter, {A:1, B:2, ..., F:6})
grade_full_ordinal = (grade_ordinal - 1) * 5 + grade_number  # 1-30
```

#### Binned Features (4)
- Credit score categories (Poor/Fair/Good)
- Debt ratio levels (Low/Medium/High)
- Income brackets
- Interest rate tiers

#### Log Transformations (2)
- `annual_income_log` (reduced right skew)
- `loan_amount_log` (normalized distribution)

### 3. Modeling Pipeline

#### Baseline Models
| Model | Validation AUC | Train-Val Gap |
|-------|---------------|---------------|
| Logistic Regression | 0.9109 | 0.0004 |
| Decision Tree | 0.9110 | 0.0046 |
| **Random Forest** | **0.9129** | 0.0144 |

**Insight:** 91% baseline AUC confirmed feature engineering quality

#### Advanced Models (Gradient Boosting)
| Model | Validation AUC | Train-Val Gap | Training Time |
|-------|---------------|---------------|---------------|
| **XGBoost (Tuned)** | **0.9153** | **0.0064** | 1161s |
| XGBoost (Default) | 0.9150 | 0.0123 | 49s |
| LightGBM (Default) | 0.9150 | 0.0156 | 9s |
| LightGBM (Tuned) | 0.9149 | 0.0041 | 647s |
| CatBoost | 0.9146 | 0.0030 | 41s |

**Hyperparameter Tuning:**
- Method: RandomizedSearchCV (20 iterations, 3-fold CV)
- Parameters tuned: `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, regularization terms
- Class imbalance handling: `scale_pos_weight = 3.97`

### 4. Model Evaluation

**Final Model Performance:**
- **Validation AUC:** 0.9153
- **Public Leaderboard AUC:** 0.9150 (Kaggle)
- **Generalization Gap:** 0.03% (exceptional stability!)
- **Kaggle Rank:** 2156

**Interpretation:** Model correctly ranks a random defaulter higher than a random payer **91.53%** of the time.

**Prediction Confidence (Test Set):**
- High Confidence Will Pay Back (≥0.9): 26.18%
- Medium Confidence Will Pay Back (0.7-0.9): 29.14%
- Uncertain (0.3-0.7): 27.86%
- Medium Confidence Will Default (0.1-0.3): 5.68%
- High Confidence Will Default (<0.1): 11.14%

---

## 📈 Key Results

### Feature Importance (Top 10)
Based on XGBoost's gain metric:
1. `grade_full_ordinal` - Ordinal loan grade encoding
2. `credit_score` - FICO credit score
3. `debt_to_income_ratio` - Debt burden indicator
4. `financial_health_score` - credit/debt ratio
5. `interest_rate` - Loan interest rate
6. `credit_debt_interaction` - Combined risk metric
7. `grade_ordinal` - Grade letter encoding
8. `loan_to_income_ratio` - Loan affordability
9. `high_risk_employment` - Unemployed/Student flag
10. `payment_burden` - Monthly payment ratio

### Model Convergence Analysis
All five gradient boosting models converged to **0.914-0.915 AUC**, suggesting:
- ✅ Feature ceiling reached (minimal additional signal available)
- ✅ Robust feature engineering (baseline already captured most patterns)
- ✅ Stable predictions across different algorithms

---

## 🚀 Technologies Used

**Languages & Libraries:**
- Python 3.8+
- pandas, numpy (data manipulation)
- scikit-learn (preprocessing, baseline models, evaluation)
- XGBoost, LightGBM, CatBoost (gradient boosting)
- matplotlib, seaborn (visualization)
- scipy (statistical testing)

**Techniques:**
- Stratified K-Fold Cross-Validation
- Randomized Hyperparameter Search
- Feature Engineering & Selection
- Class Imbalance Handling
- ROC-AUC Optimization

---

## 💻 Installation & Usage

### Prerequisites
```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn scipy
```

### Running the Project

1. **Clone the repository**
```bash
git clone https://github.com/Neeraj-0217/LoanPaybackPrediction.git
cd LoanPaybackPrediction
```

2. **Explore the notebooks**
```bash
jupyter notebook Notebooks/EDA.ipynb
jupyter notebook Notebooks/Modeling.ipynb
```

3. **Generate predictions** (optional)
```bash
cd 03_Scripts
python model_training.py
```

---

## 📊 Sample Visualizations

### Credit-Debt Interaction Heatmap
Shows 72% default rate for poor credit + high debt vs 5% for good credit + low debt

### ROC Curves Comparison
Compares baseline models (Logistic Regression, Random Forest) with advanced gradient boosting models

### Feature Importance
Top 20 most predictive features from the final XGBoost model

### Prediction Confidence Distribution
Breakdown of model confidence across test set predictions

*(All visualizations available in `Results/`)*

---

## 🎯 Key Learnings & Insights

### What Worked Well
1. **Feature Engineering was Critical**
   - Even simple Logistic Regression achieved 91% AUC
   - Interaction features captured non-linear patterns
   
2. **Domain Knowledge Drove Performance**
   - Credit-debt interaction insight (72% vs 5%) directly translated to features
   - Employment risk flags provided strong signal
   
3. **Model Stability Over Complexity**
   - All advanced models converged to similar scores
   - Minimal overfitting across all approaches
   - Perfect generalization to unseen data

### Challenges & Solutions
- **Class Imbalance (20/80 split)**
  - Solution: Used `scale_pos_weight` and stratified sampling
  
- **High Cardinality in grade_subgrade**
  - Solution: Ordinal encoding based on observed risk progression
  
- **Feature Ceiling at 0.915**
  - Insight: Systematic feature engineering captured available signal; further gains would require ensemble methods or external data

---

## 📚 Future Improvements

To push beyond 0.915 AUC:

1. **Ensemble Methods**
   - Stacking (XGBoost + LightGBM + CatBoost)
   - Weighted blending with optimized weights
   - Expected gain: +1-2% AUC → 0.925-0.935

2. **Advanced Feature Engineering**
   - Target encoding for high-cardinality categorical
   - Polynomial features (2nd/3rd degree interactions)
   - Time-based features if temporal data available

3. **External Data Sources**
   - Macroeconomic indicators
   - Industry-specific default rates
   - Geographic risk factors

4. **Deep Learning**
   - Neural networks for automatic feature learning
   - Embeddings for categorical variables

---

## 👨‍💻 Author

**Your Name**
- GitHub: [@Neeraj-0217](https://github.com/Neeraj-0217)
- LinkedIn: [Neeraj Kumar](https://www.linkedin.com/in/neeraj-kumar-02nrj25/)
- Email: neerajbauri02@zohomail.in

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset source: [Kaggle Loan Prediction Competition](https://www.kaggle.com/competitions/playground-series-s5e11)
- Inspiration from various Kaggle kernels and discussions
- scikit-learn, XGBoost, and LightGBM documentation

---

## 📞 Contact

For questions, suggestions, or collaborations:
- Open an issue on GitHub
- Email: neerajbauri02@zohomail.in
- Connect on LinkedIn

---

**⭐ If you found this project helpful, please consider giving it a star!**