"""
ML Model predictor
Loads model, scaler and makes predictions
"""
import pickle
from typing import Dict

import numpy as np

from api.ml.preprocessing import LoanPreprocessor


class LoanPredictor:
    """Handles model loading and prediction"""

    def __init__(self, model_path: str, scaler_path: str):
        """
        Initialize predictor with model and scaler

        Args:
            model_path: Path to saved model (.pkl)
            scaler_path: Path to saved scaler (.pkl)
        """
        self.model = self._load_model(model_path)
        self.scaler = self._load_scaler(scaler_path)
        self.preprocessor = LoanPreprocessor()

        # Will be set after first prediction or loaded from training
        self.feature_names = None

    def _load_model(self, path: str):
        """Load pickled model"""
        try:
            with open(path, 'rb') as f:
                model = pickle.load(f)
            print(f"✓ Model loaded from {path}")
            return model
        except Exception as e:
            raise Exception(f"Failed to load model from {path}: {str(e)}")

    def _load_scaler(self, path: str):
        """Load pickled scaler"""
        try:
            with open(path, 'rb') as f:
                scaler = pickle.load(f)
            print(f"✓ Scaler loaded from {path}")
            return scaler
        except Exception as e:
            raise Exception(f"Failed to load scaler from {path}: {str(e)}")

    def preprocess(self, input_data: Dict) -> np.ndarray:
        """
        Preprocess input data

        Args:
            input_data: Dictionary with raw features

        Returns:
            Scaled feature array ready for model
        """
        # Feature engineering: 11 features → 43 features
        df_engineered = self.preprocessor.transform(input_data)

        # Store feature names on first run
        if self.feature_names is None:
            self.feature_names = df_engineered.columns.tolist()

        # Scale features
        X_scaled = self.scaler.transform(df_engineered)

        return X_scaled

    def predict(self, input_data: Dict) -> Dict:
        """
        Make prediction on input data

        Args:
            input_data: Dictionary with 11 raw features

        Returns:
            Dictionary with prediction results
        """
        try:
            # Preprocess
            X = self.preprocess(input_data)

            # Get prediction probability
            probability = self.model.predict_proba(X)[0, 1]  # Probability of class 1 (paid back)

            # Binary prediction
            prediction = int(probability >= 0.5)

            # Prediction label
            prediction_label = "Will Pay Back" if prediction == 1 else "Will Default"

            # Risk level
            if probability >= 0.8:
                risk_level = "Low"
            elif probability >= 0.5:
                risk_level = "Medium"
            else:
                risk_level = "High"

            # Confidence (how far from decision boundary)
            confidence = max(probability, 1 - probability)

            return {
                "probability": float(probability),
                "prediction": prediction,
                "prediction_label": prediction_label,
                "risk_level": risk_level,
                "confidence": float(confidence)
            }

        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")

    def get_model_info(self) -> Dict:
        """Get model metadata"""
        return {
            "model_type": type(self.model).__name__,
            "n_features": len(self.feature_names) if self.feature_names else "Unknown",
            "validation_auc": 0.9153,
            "version": "1.0"
        }

# Temporary test
if __name__ == "__main__":
    model_path = "../../Models/best_model.pkl"
    scaler_path = "../../Models/scaler.pkl"
    predictor = LoanPredictor(model_path, scaler_path)

    print(predictor.get_model_info())


    input_data = {
        'annual_income': 593994,
        'debt_to_income_ratio': 0.049,
        'credit_score': 626,
        'loan_amount': 11461.42,
        'interest_rate': 14.73,
        'gender': 'Female',
        'marital_status': 'Single',
        'education_level': 'High School',
        'employment_status': 'Employed',
        'loan_purpose': 'Other',
        'grade_subgrade': 'D5',
    }

    result = predictor.predict(input_data)
    print(result)
