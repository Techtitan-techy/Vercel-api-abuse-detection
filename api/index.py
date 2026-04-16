from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import Dict, Optional
import time
import os
import sys

# Add the parent directory to sys.path so we can import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import FeatureExtractor
from models import RuleBasedDetector, StatisticalDetector, MLEnsembleDetector

app = FastAPI(title="API Abuse Detection System", version="1.0.0")

# Initialize detectors
feature_extractor = FeatureExtractor()
rule_detector = RuleBasedDetector()
statistical_detector = StatisticalDetector()
ml_detector = MLEnsembleDetector()

# Set base path for models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["XGBOOST_MODEL_PATH"] = os.path.join(BASE_DIR, "models", "trained", "xgboost_model.json")
os.environ["LSTM_MODEL_PATH"] = os.path.join(BASE_DIR, "models", "trained", "lstm_model.pth")
os.environ["AUTOENCODER_MODEL_PATH"] = os.path.join(BASE_DIR, "models", "trained", "autoencoder_model.pth")

try:
    ml_detector.load_models()
    print("✓ Pre-trained models loaded")
except Exception as e:
    print(f"⚠ Model loading issue: {e}")

class APIRequest(BaseModel):
    user_id: str
    ip: str
    endpoint: str
    method: str = "GET"
    status_code: int = 200
    user_agent: str = ""
    params: Optional[Dict] = None
    body: Optional[str] = ""
    geolocation: Optional[Dict] = None
    timestamp: Optional[float] = None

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
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return DetectionResponse(
            action="allow",
            confidence=0.0,
            risk_score=0.0,
            reason=f"Error in detection: {str(e)}",
            latency_ms=(time.time() - start_time) * 1000,
            details={}
        )

@app.get("/api/stats")
async def get_statistics():
    return {
        "rule_detector": rule_detector.get_statistics(),
        "statistical_detector": statistical_detector.get_statistics(),
        "ml_ensemble": ml_detector.get_statistics()
    }
