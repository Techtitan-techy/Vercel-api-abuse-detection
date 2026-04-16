import os

REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
REDIS_DB = int(os.environ.get("REDIS_DB", 0))

RULE_BASED_THRESHOLDS = {
    "requests_per_minute": 60,
    "requests_per_5min": 250,
    "failed_auth_per_hour": 5,
    "error_rate_threshold": 0.50,
    "endpoint_diversity_threshold": 50
}

EWMA_ALPHA = 0.3
EWMA_THRESHOLD = 3.0
ISOLATION_FOREST_CONTAMINATION = 0.01

ENSEMBLE_WEIGHTS = {
    "xgboost": 0.55,
    "lstm": 0.30,
    "autoencoder": 0.15
}

DETECTION_THRESHOLD = 0.55
ADAPTIVE_THRESHOLD_ALPHA = 0.1
AUTOENCODER_PERCENT_THRESHOLD = 99.0

SLIDING_WINDOWS = [60, 300]
SEQUENCE_LENGTH = 15

SCALE_POS_WEIGHT = 99
SMOTE_SAMPLING_STRATEGY = 0.1

MAX_LATENCY_MS = 50

# ── Request-level analysis ──────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    "select", "drop", "union", "script", "--", "or 1=1",
    "insert", "delete", "exec", "xp_", "char(", "concat(",
    "sleep(", "benchmark(", "waitfor", "1=1", "' or '",
    "alert(", "onerror", "onload", "eval(", "javascript:",
    "</script>", "from information_schema", "cast(", "convert("
]
SPECIAL_CHARS_PATTERN = r"[<>{}()'\";=|&\\/%]"

# ── Behavioral thresholds ──────────────────────────────────────────────
BURST_RPS_THRESHOLD = 15       # requests/sec for burst indicator
IP_ENTROPY_WINDOW = 300        # seconds window for IP entropy calculation
SESSION_TTL = 3600             # seconds before session is considered expired

# ── Ordered feature names (must match normalize_features order) ────────
FEATURE_NAMES = [
    # Layer 1: Request-level
    "request_length", "num_params", "special_char_ratio",
    "suspicious_keywords", "has_sql_pattern", "has_script_tag",
    "payload_entropy", # NEW
    # Layer 2: Behavioral
    "request_rate_1m", "request_rate_5m", "error_rate_5m",
    "rate_acceleration", "time_delta", "fail_ratio",
    "unique_endpoints", "endpoint_freq", "ip_entropy",
    # Layer 2.5: Statistical
    "timing_entropy", "interval_cv", "rps_zscore",
    "ewma_diff", "payload_zscore",
    # Layer 3: Fingerprint + Sequence
    "http_method", "user_agent_suspicion", "missing_user_agent",
    "ip_user_cardinality", "failed_auth_sequence",
    # Layer 4: Advanced
    "request_similarity", "session_duration", "burst",
    "auth_fail_rate",
]
NUM_FEATURES = len(FEATURE_NAMES)

# ── Model paths ────────────────────────────────────────────────────────
XGBOOST_MODEL_PATH = os.environ.get("XGBOOST_MODEL_PATH", "models/trained/xgboost_model.json")
LSTM_MODEL_PATH = os.environ.get("LSTM_MODEL_PATH", "models/trained/lstm_model.pth")
AUTOENCODER_MODEL_PATH = os.environ.get("AUTOENCODER_MODEL_PATH", "models/trained/autoencoder_model.pth")
FEATURE_SCALER_PATH = os.environ.get("FEATURE_SCALER_PATH", "models/trained/feature_scaler.pkl")

# ── External services ──────────────────────────────────────────────────
POSTGRES_DSN = os.environ.get("POSTGRES_DSN", "postgresql://user:password@localhost:5432/api_abuse_detection")
CLICKHOUSE_HOST = os.environ.get("CLICKHOUSE_HOST", "localhost")
CLICKHOUSE_PORT = int(os.environ.get("CLICKHOUSE_PORT", 9000))

ENABLE_PROMETHEUS = os.environ.get("ENABLE_PROMETHEUS", "True").lower() == "true"
PROMETHEUS_PORT = int(os.environ.get("PROMETHEUS_PORT", 9090))
