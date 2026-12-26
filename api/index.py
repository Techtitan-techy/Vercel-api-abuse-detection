from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Any, Dict, Optional
import json
import re
import os
import time

IS_PRODUCTION = os.getenv("VERCEL", "0") == "1" or os.getenv("ENVIRONMENT", "").lower() == "production"
app = FastAPI(
    title="API Abuse Detection Demo",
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
    params: Optional[Dict[str, Any]] = None
    body: Optional[str] = Field(default="", max_length=8192)
    geolocation: Optional[Dict[str, Any]] = None
    timestamp: Optional[float] = None

    @field_validator("method")
    @classmethod
    def normalize_method(cls, value):
        normalized = value.upper()
        if normalized not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}:
            raise ValueError("Unsupported HTTP method")
        return normalized


    @field_validator("params", "geolocation")
    @classmethod
    def limit_object_size(cls, value):
        if value is not None and len(json.dumps(value, default=str)) > 8192:
            raise ValueError("Object exceeds the 8 KB limit")
        return value


class DetectionResponse(BaseModel):
    action: str
    confidence: float
    risk_score: float
    reason: str
    latency_ms: float
    details: Dict[str, Any]


DEMO_RULES = (
    (
        "sqli",
        re.compile(
            r"\bselect\b.*\bfrom\b|\bunion\b\s+select\b|\b(?:or|and)\b\s+['\"]?\d+\s*=\s*\d+|--|/\*",
            re.IGNORECASE | re.DOTALL,
        ),
        0.93,
    ),
    (
        "xss",
        re.compile(r"<\s*script\b|javascript\s*:|on\w+\s*=", re.IGNORECASE),
        0.91,
    ),
    (
        "path_traversal",
        re.compile(r"(?:\.\./){2,}|%2e%2e(?:%2f|/)", re.IGNORECASE),
        0.90,
    ),
)
SYNTHETIC_ATTACK_INTERVAL = 8

request_count = 0
blocked_count = 0
rate_limited_count = 0

@app.get("/api")
async def root():
    return {
        "service": "API Abuse Detection Demo",
        "status": "running",
        "version": "1.0.0",
        "mode": "demo",
        "layers": ["rule_based", "statistical", "ml_ensemble"],
        "synthetic_attack_interval": SYNTHETIC_ATTACK_INTERVAL,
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
    global request_count, blocked_count, rate_limited_count
    start_time = time.perf_counter()
    request_count += 1

    payload = " ".join(
        (
            request.endpoint,
            request.body or "",
            json.dumps(request.params or {}, default=str),
        )
    )
    for rule, pattern, confidence in DEMO_RULES:
        if pattern.search(payload):
            blocked_count += 1
            return DetectionResponse(
                action="block",
                confidence=confidence,
                risk_score=confidence,
                reason=f"demo_rule_{rule}",
                latency_ms=(time.perf_counter() - start_time) * 1000,
                details={"layer": "rule_based", "rule": rule, "mode": "demo"},
            )

    if request_count % SYNTHETIC_ATTACK_INTERVAL == 0:
        blocked_count += 1
        return DetectionResponse(
            action="block",
            confidence=0.86,
            risk_score=0.86,
            reason="demo_synthetic_attack",
            latency_ms=(time.perf_counter() - start_time) * 1000,
            details={
                "layer": "ml_ensemble",
                "mode": "demo",
                "signal": "scheduled_synthetic_event",
            },
        )

    if len(request.params or {}) > 30:
        action = "rate_limit"
        confidence = 0.76
        layer = "statistical"
        reason = "demo_parameter_volume"
        rate_limited_count += 1
    elif request.status_code >= 500:
        action = "rate_limit"
        confidence = 0.70
        layer = "statistical"
        reason = "demo_server_error"
        rate_limited_count += 1
    else:
        action = "allow"
        confidence = 0.08
        layer = "ml_ensemble"
        reason = "demo_heuristic_allow"

    return DetectionResponse(
        action=action,
        confidence=confidence,
        risk_score=confidence,
        reason=reason,
        latency_ms=(time.perf_counter() - start_time) * 1000,
        details={"layer": layer, "mode": "demo", "consensus": False},
    )


@app.get("/api/stats")
async def get_statistics():
    return {
        "mode": "demo",
        "note": "Counters are instance-local and may reset between serverless invocations.",
        "synthetic_attack_interval": SYNTHETIC_ATTACK_INTERVAL,
        "requests": request_count,
        "blocked": blocked_count,
        "rate_limited": rate_limited_count,
        "rule_detector": {
            "detector": "rule_based_demo",
            "rules": [rule for rule, _, _ in DEMO_RULES],
        },
        "statistical_detector": {
            "detector": "statistical_demo",
            "enabled": True,
        },
        "ml_ensemble": {
            "detector": "demo_heuristic",
            "enabled": False,
        },
    }
