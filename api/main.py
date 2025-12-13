"""
FastAPI application for loan Default Prediction
Servers ML model via REST API
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).resolve().parent))

from api.models import (
    LoanRequest,
    PredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    ErrorResponse
)
from api.ml.predictor import LoanPredictor

## CONFIGURATION

# Path to model artifacts
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "Models" / "best_model.pkl"
SCALER_PATH = BASE_DIR / "Models" / "scaler.pkl"

## APP INITIALIZATION

app = FastAPI(
    title="Loan Default Prediction API",
    description="""
    REST API for predicting loan default probability using machine learning.
    
    # Features
    * Predict loan default risk
    * 91.5% AUC validation accuracy
    * Automated feature engineering (11 -> 43 features)
    * Input validation and error handling
    
    # Model Details
    * Algorithm: XGBoost (Gradient Boosting)
    * Training samples: 594k loans
    * Features: 43 engineered features
    * Target: Binary classification (Default vs Paid Back)
    """,
    version="1.0.0",
    contact={
        "name": "Neeraj Kumar",
        "url": "https://github.com/Neeraj-0217/LoanPaybackPrediction"
    }
)

# CORS middleware (allows requests from web browsers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

## LOAD MODEL ON STARTUP

predictor = None

@app.on_event("startup")
async def load_model():
    """Load ML model when API starts"""
    global predictor
    try:
        print("=" * 60)
        print("Loading ML model...")
        print(f"Model path: {MODEL_PATH}")
        print(f"Scaler path: {SCALER_PATH}")

        predictor = LoanPredictor(
            model_path=str(MODEL_PATH),
            scaler_path=str(SCALER_PATH),
        )

        print("Model loaded successfully!")
        print("=" * 60)
    except Exception as e:
        print("Failed to load ML model: {str(e)}")
        print("=" * 60)
        raise

## ENDPOINTS

@app.get(
    "/",
    summary="Root endpoint",
    description="Welcome message and API information"
)
async def root():
    """Root endpoint - API information"""
    return {
        "message": "Loan Default Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "predict": "POST /predict",
            "health": "GET /health",
            "model_info": "GET /model/info"
        }
    }

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check if API and model are ready"
)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if predictor is not None else "unhealthy",
        "model_loaded": predictor is not None
    }

@app.get(
    "/model_info",
    response_model=ModelInfoResponse,
    summary="Model info",
    description="Get details about the model"
)
async def model_info():
    """Get model metadata"""
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model unavailable",
        )

    info = predictor.get_model_info()
    return info

@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict loan default risk",
    description="Predict probability on loan default based on applicant data",
)
async def predict(request: LoanRequest):
    """
    Predict loan default probability

    :param request: raw loan application data (11 features)
    :return:
        - Probability of loan being paid back
        - Binary prediction (0=Default, 1=Paid Back)
        - Risk level (low/Medium/High)
        - Confidence score

    The API automatically performs feature engineering to create 43 features from the input data.
    """
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model unavailable",
        )

    try:
        # Convert Pydantic model to dict
        input_data = request.dict()

        # Make prediction
        result = predictor.predict(input_data)

        return result

    except ValueError as e:
        # Input validation errors
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input data format: {str(e)}"
        )

    except Exception as e:
        # Unexpected errors
        print(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed. Please check your input and try again.",
        )

## ERROR HANDLERS

@app.exception_handler(Exception)
async def global_exception_handler(req, exc):
    """Catch-all exception handler"""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "detail": str(exc)
        }
    )

## RUN SERVER

if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 60)
    print("Starting Loan Prediction API...")
    print("=" * 60)
    print("Docs available at: http://localhost:8000/docs")
    print("=" * 60 + "\n")

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )