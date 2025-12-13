# api/__init__.py
"""
Loan Prediction API Package
"""
__version__ = "1.0.0"


# api/ml/__init__.py
"""
Machine Learning module
Contains preprocessing and prediction logic
"""
from api.ml.predictor import LoanPredictor
from api.ml.preprocessing import LoanPreprocessor

__all__ = ['LoanPredictor', 'LoanPreprocessor']