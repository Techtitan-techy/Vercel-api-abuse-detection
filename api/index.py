from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Dict, Optional
import time
import os
import sys

# Resolve model and module paths before importing project modules.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
os.environ.setdefault("XGBOOST_MODEL_PATH", os.path.join(BASE_DIR, "models", "trained", "xgboost_model.json"))
os.environ.setdefault("LSTM_MODEL_PATH", os.path.join(BASE_DIR, "models", "trained", "lstm_model.pth"))
os.environ.setdefault("AUTOENCODER_MODEL_PATH", os.path.join(BASE_DIR, "models", "trained", "autoencoder_model.pth"))

from features import FeatureExtractor
from models import RuleBasedDetector, StatisticalDetector, MLEnsembleDetector

IS_PRODUCTION = os.getenv("VERCEL", "0") == "1" or os.getenv("ENVIRONMENT", "").lower() == "production"
app = FastAPI(
    title="API Abuse Detection System",
    version="1.0.0",
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()] if IS_PRODUCTION else ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Initialize detectors
feature_extractor = FeatureExtractor()
rule_detector = RuleBasedDetector()
statistical_detector = StatisticalDetector()
ml_detector = MLEnsembleDetector()

try:
    ml_detector.load_models()
    print("Pre-trained models loaded")
except Exception as e:
    print(f"Model loading issue: {type(e).__name__}")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response

class APIRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    ip: str = Field(..., min_length=3, max_length=45)
    endpoint: str = Field(..., min_length=1, max_length=512)
    method: str = Field(default="GET", min_length=1, max_length=16)
    status_code: int = Field(default=200, ge=100, le=599)
    user_agent: str = Field(default="", max_length=512)
    params: Optional[Dict] = None
    body: Optional[str] = Field(default="", max_length=8192)
    geolocation: Optional[Dict] = None
    timestamp: Optional[float] = None

    @field_validator("method")
    @classmethod
    def normalize_method(cls, value):
        normalized = value.upper()
        if normalized not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}:
            raise ValueError("Unsupported HTTP method")
        return normalized

class DetectionResponse(BaseModel):
    action: str
    confidence: float
    risk_score: float
    reason: str
    latency_ms: float
    details: Dict

@app.get("/api")
async def root():
    return {
        "service": "API Abuse Detection System",
        "status": "running",
        "version": "1.0.0",
        "layers": ["rule_based", "statistical", "ml_ensemble"]
    }

@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "service": "api-abuse-detection",
        "version": "1.0.0",
    }

@app.post("/api/detect", response_model=DetectionResponse)
async def detect_abuse(request: APIRequest):
    start_time = time.time()

    request_dict = {
        'user_id': request.user_id,
        'ip': request.ip,
        'endpoint': request.endpoint,
        'method': request.method,
        'status_code': request.status_code,
        'user_agent': request.user_agent,
        'params': request.params or {},
        'body': request.body or '',
        'geolocation': request.geolocation,
        'timestamp': request.timestamp or time.time()
    }

    try:
        features = feature_extractor.extract_features(request_dict)
        rule_result = rule_detector.detect(request.user_id, request.ip, features)

        if rule_result['is_attack']:
            latency_ms = (time.time() - start_time) * 1000
            return DetectionResponse(
                action=rule_result['action'],
                confidence=rule_result['confidence'],
                risk_score=rule_result['confidence'],
                reason=rule_result['reason'],
                latency_ms=latency_ms,
                details={'layer': 'rule_based', 'rule': rule_result['rule']}
            )

        feature_array = feature_extractor.normalize_features(features)
        stat_result = statistical_detector.detect(request.user_id, feature_array, features)

        if stat_result['is_anomaly'] and stat_result['anomaly_score'] > 0.85:
            latency_ms = (time.time() - start_time) * 1000
            return DetectionResponse(
                action='rate_limit',
                confidence=stat_result['anomaly_score'],
                risk_score=stat_result['anomaly_score'],
                reason=f"statistical_anomaly ({stat_result['method']})",
                latency_ms=latency_ms,
                details={'layer': 'statistical', 'method': stat_result['method']}
            )

        sequence_features = feature_extractor.extract_sequence_features_for_lstm(request.user_id)
        ml_result = ml_detector.detect(feature_array, sequence_features)

        if ml_result['prediction'] == 'attack':
            if ml_result['ensemble_score'] > 0.85:
                action = 'block'
            elif ml_result['ensemble_score'] > 0.65:
                action = 'rate_limit'
            else:
                action = 'allow'
        else:
            action = 'allow'

        combined_score = max(ml_result['ensemble_score'], stat_result['anomaly_score'] * 0.8)
        latency_ms = (time.time() - start_time) * 1000

        return DetectionResponse(
            action=action,
            confidence=ml_result['ensemble_score'],
            risk_score=combined_score,
            reason=f"ml_ensemble decision",
            latency_ms=latency_ms,
            details={
                'layer': 'ml_ensemble',
                'consensus': ml_result['consensus']
            }
        )
    except Exception as exc:
        print(f"Detection failed: {type(exc).__name__}")
        raise HTTPException(status_code=503, detail="Detection engine temporarily unavailable")

@app.get("/api/stats")
async def get_statistics():
    return {
        "rule_detector": rule_detector.get_statistics(),
        "statistical_detector": statistical_detector.get_statistics(),
        "ml_ensemble": ml_detector.get_statistics()
    }
