# 🏦 Loan Payback Prediction

> An end-to-end machine learning project with production-ready REST API for predicting loan default risk using gradient boosting models

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Latest-red.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📊 Project Overview

Built a production-ready loan default prediction system achieving **91.5% AUC** on Kaggle's loan dataset, complete with a REST API for real-time predictions. The project demonstrates a complete ML pipeline from exploratory data analysis through model deployment, with emphasis on feature engineering, model generalization, and API development.

### Key Achievements
- 🎯 **91.53% Validation AUC** with minimal overfitting (0.64% train-val gap)
- 📈 **91.50% Public Leaderboard AUC** (Kaggle Competition)
- 🔧 **43 engineered features** from 11 original features
- ⚡ **Perfect generalization** - validation and test performance within 0.03%
- 🚀 **Production-ready REST API** with FastAPI, automatic documentation, and <100ms latency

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
│   ├── feature_engineering.py # Feature creation utilities (placeholder)
│   ├── model_training.py      # Training pipeline (placeholder)
│   └── utils.py               # Helper functions (placeholder)
├── Models/
│   ├── best_model.pkl         # Trained XGBoost model (91.53% AUC)
│   └── scaler.pkl             # Feature scaler
├── Results/
│   ├── final_predictions.csv  # Test set predictions
│   └── *.png                  # Visualizations
├── api/                        # REST API (NEW!)
│   ├── __init__.py
│   ├── main.py                # FastAPI application
│   ├── models.py              # Pydantic schemas
│   └── ml/
│       ├── __init__.py
│       ├── predictor.py       # ML inference logic
│       └── preprocessing.py   # Feature engineering pipeline
├── requirements.txt
└── README.md
```

---

## 🔍 Problem Statement

Predict whether a borrower will pay back their loan based on financial and demographic features. This is a **binary classification problem** with significant class imbalance (20% defaults, 80% paid back).

### Dataset
- **Training samples:** 593,994
- **Test samples:** 254,569
- **Features:** 11 original → 43 engineered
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

Created **43 features** from 11 original features based on domain insights:

#### Interaction Features
```python
# Credit-Debt Interactions (captures 72% vs 5% pattern)
credit_debt_interaction = credit_score * (1 - debt_to_income_ratio)
financial_health_score = credit_score / (debt_to_income_ratio + 0.01)
risk_score = debt_to_income_ratio * (850 - credit_score)

# Loan Affordability
loan_to_income_ratio = loan_amount / annual_income
monthly_payment_ratio = (loan_amount * interest_rate / 100 / 12) / (annual_income / 12)
debt_service_coverage = annual_income / (loan_amount * interest_rate / 100)
```

#### Employment Risk Flags
```python
high_risk_employment = 1 if status in ['Unemployed', 'Student'] else 0
stable_employment = 1 if status in ['Employed', 'Self-employed'] else 0
```

#### Grade Engineering
```python
grade_ordinal = map(grade_letter, {A:1, B:2, ..., F:6})
grade_full_ordinal = (grade_ordinal - 1) * 5 + grade_number  # 1-30
```

#### Categorical Binning & One-Hot Encoding
- Credit score categories (Poor/Fair/Good)
- Debt ratio levels (Low/Medium/High)
- Income brackets
- One-hot encoding for gender, education, employment, loan purpose

#### Log Transformations
- `log_annual_income` (reduced right skew)
- `log_loan_amount` (normalized distribution)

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

**Interpretation:** Model correctly ranks a random defaulter higher than a random payer **91.53%** of the time.

---

## 🚀 REST API 

Built a production-ready FastAPI application that serves the ML model via REST endpoints.

### API Features
- ✅ **Automated Feature Engineering:** Transforms 11 raw inputs → 43 model-ready features
- ✅ **Input Validation:** Pydantic schemas with type checking and constraints
- ✅ **Error Handling:** Comprehensive exception handling with meaningful error messages
- ✅ **Auto Documentation:** Interactive Swagger UI at `/docs`
- ✅ **Health Monitoring:** Health check and model info endpoints
- ✅ **Fast Inference:** <100ms prediction latency with in-memory model caching

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information and welcome message |
| `/health` | GET | Health check - verify API and model status |
| `/model/info` | GET | Model metadata (type, features, accuracy) |
| `/predict` | POST | Make loan default prediction |

### Quick Start

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Start the API:**
```bash
python api/main.py
```

**3. Open interactive docs:**
```
http://localhost:8000/docs
```

### API Usage Example

**Request:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "annual_income": 50000,
    "debt_to_income_ratio": 0.15,
    "credit_score": 720,
    "loan_amount": 15000,
    "interest_rate": 12.5,
    "gender": "Male",
    "education_level": "Bachelor'\''s",
    "employment_status": "Employed",
    "loan_purpose": "Debt consolidation",
    "grade_subgrade": "B3"
  }'
```

**Response:**
```json
{
  "probability": 0.89,
  "prediction": 1,
  "prediction_label": "Will Pay Back",
  "risk_level": "Low",
  "confidence": 0.89
}
```

### API Architecture

```
Client Request (JSON)
    ↓
FastAPI Application
    ↓
Input Validation (Pydantic)
    ↓
Feature Engineering (11 → 43 features)
    ↓
Feature Scaling (StandardScaler)
    ↓
XGBoost Model Prediction
    ↓
Response (JSON with probability, risk level)
```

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
10. `monthly_payment_ratio` - Monthly payment burden

### Model Convergence Analysis
All five gradient boosting models converged to **0.914-0.915 AUC**, suggesting:
- ✅ Feature ceiling reached (minimal additional signal available)
- ✅ Robust feature engineering (baseline already captured most patterns)
- ✅ Stable predictions across different algorithms

---

## 💻 Technologies Used

**Languages & Frameworks:**
- Python 3.10+
- FastAPI (REST API)
- Pydantic (data validation)

**ML Libraries:**
- pandas, numpy (data manipulation)
- scikit-learn (preprocessing, baseline models, evaluation)
- XGBoost, LightGBM, CatBoost (gradient boosting)

**Visualization & Analysis:**
- matplotlib, seaborn (visualization)
- scipy (statistical testing)

**Techniques:**
- Stratified K-Fold Cross-Validation
- Randomized Hyperparameter Search
- Feature Engineering & Selection
- Class Imbalance Handling
- ROC-AUC Optimization
- REST API Development
- Input Validation & Error Handling

---

## 💻 Installation & Usage

### Prerequisites
```bash
pip install -r requirements.txt
```

**Or install manually:**
```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost matplotlib seaborn scipy fastapi uvicorn pydantic
```

### Running the Project

**1. Clone the repository:**
```bash
git clone https://github.com/Neeraj-0217/LoanPaybackPrediction.git
cd LoanPaybackPrediction
```

**2. Explore the notebooks:**
```bash
jupyter notebook 02_Notebooks/01_EDA.ipynb
jupyter notebook 02_Notebooks/02_Modeling.ipynb
```

**3. Run the API:**
```bash
python api/main.py
```
Then visit: http://localhost:8000/docs

**4. Make predictions programmatically:**
```python
import requests

url = "http://localhost:8000/predict"
data = {
    "annual_income": 50000,
    "debt_to_income_ratio": 0.15,
    "credit_score": 720,
    "loan_amount": 15000,
    "interest_rate": 12.5,
    "gender": "Male",
    "education_level": "Bachelor's",
    "employment_status": "Employed",
    "loan_purpose": "Debt consolidation",
    "grade_subgrade": "B3"
}

response = requests.post(url, json=data)
print(response.json())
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

4. **API Development Best Practices**
   - Modular code structure with separation of concerns
   - Comprehensive input validation prevents errors
   - Automatic documentation improves developer experience

### Challenges & Solutions
- **Class Imbalance (20/80 split)**
  - Solution: Used `scale_pos_weight` and stratified sampling
  
- **High Cardinality in grade_subgrade**
  - Solution: Ordinal encoding based on observed risk progression
  
- **Feature Ceiling at 0.915**
  - Insight: Systematic feature engineering captured available signal; further gains would require ensemble methods or external data

- **Preprocessing Pipeline Consistency**
  - Solution: Replicated exact training preprocessing in API with proper column ordering

---

## 📚 Future Improvements

### Model Performance
1. **Ensemble Methods**
   - Stacking (XGBoost + LightGBM + CatBoost)
   - Weighted blending with optimized weights
   - Expected gain: +1-2% AUC → 0.925-0.935

2. **Advanced Feature Engineering**
   - Target encoding for high-cardinality categoricals
   - Polynomial features (2nd/3rd degree interactions)
   - Time-based features if temporal data available

3. **External Data Sources**
   - Macroeconomic indicators
   - Industry-specific default rates
   - Geographic risk factors

### API & Deployment
1. **Docker Containerization**
   - Create Dockerfile for easy deployment
   - Docker Compose for multi-container setup

2. **Cloud Deployment**
   - Deploy to AWS (Elastic Beanstalk, Lambda)
   - Deploy to Google Cloud Run
   - Deploy to Heroku/Railway/Render

3. **Additional Features**
   - Authentication (API keys, JWT tokens)
   - Rate limiting
   - Request logging and monitoring
   - Batch prediction endpoint
   - Model versioning and A/B testing

4. **Frontend Interface**
   - Streamlit dashboard
   - React web application
   - Mobile app integration

---

## 👨‍💻 Author

**Neeraj Kumar**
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
- scikit-learn, XGBoost, LightGBM, and FastAPI documentation

---

## 📞 Contact

For questions, suggestions, or collaborations:
- Open an issue on GitHub
- Email: neerajbauri02@zohomail.in
- Connect on LinkedIn: [Neeraj Kumar](https://www.linkedin.com/in/neeraj-kumar-02nrj25/)

---

**⭐ If you found this project helpful, please consider giving it a star!**
