"""
Preprocessing pipeline for loan prediction
Matches EXACT training preprocessing - transforms 11 raw features into 42 features
"""
import pandas as pd
import numpy as np
from typing import Dict


class LoanPreprocessor:
    """Handles all feature engineering for loan prediction - matches training exactly"""

    def __init__(self):
        # Exact column order from training (excluding 'id' and target)
        self.expected_columns = [
            'id', 'annual_income', 'credit_score', 'loan_amount', 'interest_rate',
            'credit_debt_interaction', 'financial_health_score', 'risk_score',
            'loan_to_income_ratio', 'monthly_payment_ratio', 'credit_interest_interaction',
            'rate_over_credit', 'debt_service_coverage', 'log_annual_income',
            'log_loan_amount', 'credit_score_squared', 'credit_category',
            'debt_category', 'income_category', 'subgrade_number', 'grade_ordinal',
            'grade_full_ordinal', 'high_risk_employment', 'stable_employment',
            'high_risk_purpose', 'advanced_degree', 'is_male', 'gender_Male',
            'education_level_High School', "education_level_Master's",
            'education_level_Other', 'education_level_PhD', 'employment_status_Retired',
            'employment_status_Self-employed', 'employment_status_Student',
            'employment_status_Unemployed', 'loan_purpose_Car',
            'loan_purpose_Debt consolidation', 'loan_purpose_Education',
            'loan_purpose_Home', 'loan_purpose_Medical', 'loan_purpose_Other',
            'loan_purpose_Vacation'
        ]

    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features matching training"""
        df = df.copy()

        # Credit-debt interactions
        df['credit_debt_interaction'] = df['credit_score'] * (1 - df['debt_to_income_ratio'])
        df['financial_health_score'] = df['credit_score'] / (df['debt_to_income_ratio'] + 0.01)
        df['risk_score'] = df['debt_to_income_ratio'] * (850 - df['credit_score'])

        # Loan affordability
        df['loan_to_income_ratio'] = df['loan_amount'] / (df['annual_income'] + 1)
        df['monthly_payment_ratio'] = (df['loan_amount'] * df['interest_rate'] / 100 / 12) / (df['annual_income'] / 12 + 1)

        # Credit-interest interactions
        df['credit_interest_interaction'] = df['credit_score'] * (20 - df['interest_rate'])
        df['rate_over_credit'] = df['interest_rate'] / (df['credit_score'] + 1)

        # Debt service coverage
        df['debt_service_coverage'] = df['annual_income'] / (df['loan_amount'] * df['interest_rate'] / 100 + 1)

        return df

    def create_log_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create log-transformed features"""
        df = df.copy()

        df['log_annual_income'] = np.log1p(df['annual_income'])
        df['log_loan_amount'] = np.log1p(df['loan_amount'])

        return df

    def create_polynomial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create polynomial features"""
        df = df.copy()

        df['credit_score_squared'] = df['credit_score'] ** 2

        return df

    def create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create categorical binned features"""
        df = df.copy()

        # Credit category (as numeric: 0=Poor, 1=Fair, 2=Good)
        def credit_cat(score):
            if score < 600:
                return 0  # Poor
            elif score < 700:
                return 1  # Fair
            else:
                return 2  # Good
        df['credit_category'] = df['credit_score'].apply(credit_cat)

        # Debt category (0=Low, 1=Medium, 2=High)
        def debt_cat(ratio):
            if ratio < 0.15:
                return 0  # Low
            elif ratio < 0.3:
                return 1  # Medium
            else:
                return 2  # High
        df['debt_category'] = df['debt_to_income_ratio'].apply(debt_cat)

        # Income category (0=Low, 1=Medium, 2=High)
        def income_cat(income):
            if income < 40000:
                return 0  # Low
            elif income < 70000:
                return 1  # Medium
            else:
                return 2  # High
        df['income_category'] = df['annual_income'].apply(income_cat)

        return df

    def create_grade_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract and encode grade features"""
        df = df.copy()

        # Extract subgrade number (1-5)
        df['subgrade_number'] = df['grade_subgrade'].str[1].astype(int)

        # Ordinal encoding for grade letter
        grade_order = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6}
        df['grade_ordinal'] = df['grade_subgrade'].str[0].map(grade_order)

        # Full ordinal (A1=1, A2=2, ..., F5=30)
        df['grade_full_ordinal'] = (df['grade_ordinal'] - 1) * 5 + df['subgrade_number']

        return df

    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create binary features from categoricals"""
        df = df.copy()

        # Employment risk
        df['high_risk_employment'] = df['employment_status'].isin(['Unemployed', 'Student']).astype(int)
        df['stable_employment'] = df['employment_status'].isin(['Employed', 'Self-employed']).astype(int)

        # Loan purpose risk
        df['high_risk_purpose'] = df['loan_purpose'].isin(['Medical', 'Education']).astype(int)

        # Education
        df['advanced_degree'] = df['education_level'].isin(["Master's", 'PhD']).astype(int)

        # Gender
        df['is_male'] = (df['gender'] == 'Male').astype(int)

        return df

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode categorical variables to match training"""
        df = df.copy()

        # Gender encoding
        df['gender_Male'] = (df['gender'] == 'Male').astype(int)

        # Education level encoding
        df['education_level_High School'] = (df['education_level'] == 'High School').astype(int)
        df["education_level_Master's"] = (df['education_level'] == "Master's").astype(int)
        df['education_level_Other'] = (df['education_level'] == 'Other').astype(int)
        df['education_level_PhD'] = (df['education_level'] == 'PhD').astype(int)
        # Bachelor's is the reference category (all 0s)

        # Employment status encoding
        df['employment_status_Retired'] = (df['employment_status'] == 'Retired').astype(int)
        df['employment_status_Self-employed'] = (df['employment_status'] == 'Self-employed').astype(int)
        df['employment_status_Student'] = (df['employment_status'] == 'Student').astype(int)
        df['employment_status_Unemployed'] = (df['employment_status'] == 'Unemployed').astype(int)
        # Employed is the reference category

        # Loan purpose encoding
        df['loan_purpose_Car'] = (df['loan_purpose'] == 'Car').astype(int)
        df['loan_purpose_Debt consolidation'] = (df['loan_purpose'] == 'Debt consolidation').astype(int)
        df['loan_purpose_Education'] = (df['loan_purpose'] == 'Education').astype(int)
        df['loan_purpose_Home'] = (df['loan_purpose'] == 'Home').astype(int)
        df['loan_purpose_Medical'] = (df['loan_purpose'] == 'Medical').astype(int)
        df['loan_purpose_Other'] = (df['loan_purpose'] == 'Other').astype(int)
        df['loan_purpose_Vacation'] = (df['loan_purpose'] == 'Vacation').astype(int)
        # Business is the reference category

        return df

    def transform(self, input_data: Dict) -> pd.DataFrame:
        """
        Complete preprocessing pipeline matching training exactly

        Args:
            input_data: Dictionary with 11 raw features

        Returns:
            DataFrame with 42 features in correct order
        """
        # Convert input to DataFrame
        df = pd.DataFrame([input_data])

        # Add dummy 'id' column if not present (model expects it but doesn't use it)
        if 'id' not in df.columns:
            df['id'] = -1

        # Apply all feature engineering steps in order
        df = self.create_interaction_features(df)
        df = self.create_log_features(df)
        df = self.create_polynomial_features(df)
        df = self.create_categorical_features(df)
        df = self.create_grade_features(df)
        df = self.create_derived_features(df)

        # One-hot encode categoricals
        df = self.encode_categoricals(df)

        # Drop original categorical columns and grade_subgrade
        df = df.drop(['gender', 'education_level', 'employment_status',
                      'loan_purpose', 'grade_subgrade', 'debt_to_income_ratio'], axis=1)

        # Ensure we have exactly the expected columns in the correct order
        result_df = pd.DataFrame(columns=self.expected_columns)

        # Fill in the values we have
        for col in self.expected_columns:
            if col in df.columns:
                result_df[col] = df[col].values
            else:
                result_df[col] = 0  # Missing columns get 0

        return result_df

    # def fit_feature_names(self, feature_names: list):
    #     """Set expected feature names from training"""
    #     self.feature_names = feature_names