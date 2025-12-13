"""
Pydantic models for request/response validation
Ensures data integrity and provides automatic API documentation
"""
from pydantic import BaseModel, Field, validator
from typing import Literal

class LoanRequest(BaseModel):
    """
    Schema for loan prediction request

    Validates all 11 input features with appropriate constraints
    """
    annual_income: float = Field(
        ...,
        gt=0,
        description="Annual income in rupees",
        examples=[50000]
    )
    debt_to_income_ratio: float = Field(
        ...,
        gt=0,
        le=1,
        description="Debt to income ratio (0-1)",
        examples=[0.15]
    )
    credit_score: float = Field(
        ...,
        gt=0,
        description="Credit score (300-850)",
        examples=[720]
    )
    loan_amount: float = Field(
        ...,
        gt=0,
        description="Loan amount in rupees",
        examples=[15000]
    )
    interest_rate: float = Field(
        ...,
        gt=0,
        le=30,
        description="Interest rate percentage",
        examples=[12.5]
    )
    gender: Literal["Male", "Female", "Other"] = Field(
        ...,
        description="Gender of applicant",
        examples=["Male"]
    )
    education_level: Literal["High School", "Bachelor's", "Master's", "PhD", "Other"] = Field(
        ...,
        description="Highest education level",
        examples=["Bachelor's"]
    )
    employment_status: Literal["Employed", "Self-employed", "Unemployed", "Student", "Retired"] = Field(
        ...,
        description="Current employment status",
        examples=["Employed"]
    )
    loan_purpose: Literal[
        "Debt consolidation", "Car", "Home", "Education",
        "Business", "Medical", "Vacation", "Other"
    ] = Field(
        ...,
        description="Purpose of loan",
        examples=["Debt consolidation"]
    )
    grade_subgrade: str = Field(
        ...,
        description="Loan grade (A1-F5)",
        examples=["B3"],
        min_length=2,
        max_length=2
    )

    @validator('grade_subgrade')
    def validate_grade(cls, v):
        """Validate grade subgrade format (e.g., A1, B2, F3)"""
        if len(v) != 2:
            raise ValueError('Grade must be 2 characters (e.g., B3)')

        grade_letter = v[0].upper()
        grade_number = v[1]

        if grade_letter not in ['A', 'B', 'C', 'D', 'E', 'F']:
            raise ValueError('Grade must be A1-F5 or B1-F5')

        if grade_number not in ['1', '2', '3', '4', '5']:
            raise ValueError('Grade must be 1-5')

        return v.upper()

    class Config:
        schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """
    Schema for prediction response

    Contains all prediction details
    """
    probability: float = Field(
        ...,
        description="Probability of loan being paid back (0-1)",
        ge=0,
        le=1,
    )
    prediction: int = Field(
        ...,
        description="Binary prediction (0=Default, 1=Paid Back)",
        ge=0,
        le=1
    )
    prediction_label: str = Field(
        ...,
        description="Human-readable prediction"
    )
    risk_level: Literal["Low", "Medium", "High"] = Field(
        ...,
        description="Risk assessment level"
    )
    confidence: float = Field(
        ...,
        description="Model confidence in prediction (0-1)",
        ge=0,
        le=1
    )

    class Config:
        schema_extra = {
            "example": {
                "probability": 0.89,
                "prediction": 1,
                "prediction_label": "Will Pay Back",
                "risk_level": "Low",
                "confidence": 0.89
            }
        }

class HealthResponse(BaseModel):
    """Health Check Response"""
    status: str = Field(..., description="API health status")
    model_loaded: bool = Field(..., description="Whether model is loaded")

    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True
            }
        }

class ModelInfoResponse(BaseModel):
    """Model information response"""
    model_type: str = Field(..., description="Type of ML model")
    n_features: int = Field(..., description="Number of features")
    validation_auc: float = Field(..., description="Validation AUC score")
    version: str = Field(..., description="Model version")

    class Config:
        schema_extra = {
            "example": {
                "model_type": "XGBClassifier",
                "n_features": 43,
                "validation_auc": 0.9153,
                "version": "1.0"
            }
        }

class ErrorResponse(BaseModel):
    """Error response schema"""
    error: str = Field(..., description="Error message")
    detail: str = Field(None, description="Detailed error information")

    class Config:
        schema_extra = {
            "example": {
                "error": "Prediction failed",
                "detail": "Invalid input data format"
            }
        }