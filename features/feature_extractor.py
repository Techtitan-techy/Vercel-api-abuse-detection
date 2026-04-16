import re
import math
import numpy as np
from typing import Dict, List
from datetime import datetime
from collections import Counter
from difflib import SequenceMatcher

from features.redis_client import RedisFeatureStore
import config


class FeatureExtractor:
    """
    Extracts ~29 features across 5 layers:
        Layer 1  – Request-level   (payload content analysis)
        Layer 2  – Behavioral      (rate, timing, IP patterns)
        Layer 2.5 – Statistical    (z-scores, EWMA deviations)
        Layer 3  – Fingerprint     (user-agent, cardinality, auth)
        Layer 4  – Advanced        (similarity, session, burst)
    """

    def __init__(self):
        self.redis = RedisFeatureStore()
        self._special_re = re.compile(config.SPECIAL_CHARS_PATTERN)

    # ── Public API ─────────────────────────────────────────────────────

    def extract_features(self, request: Dict) -> Dict[str, float]:
        timestamp = request.get("timestamp", datetime.now().timestamp())
        user_id = request["user_id"]
        ip = request["ip"]

        # Build a "raw" string that combines URL + params + body for payload analysis
        raw = self._build_raw_string(request)

        features: Dict[str, float] = {}
        features.update(self._extract_request_level(raw, request))
        features.update(self._extract_behavioral(user_id, ip, request, timestamp))
        features.update(self._extract_statistical(user_id, ip, request, timestamp))
        features.update(self._extract_fingerprint(user_id, ip, request, timestamp))
        features.update(self._extract_advanced(ip, raw, timestamp))

        # Persist state *after* extraction so current request doesn't pollute its own features
        self._store_request_data(user_id, ip, request, raw, timestamp)
        
        # Cast to standard python float for JSON serialization
        return {k: float(v) for k, v in features.items()}

    # ── Layer 1: Request-Level ─────────────────────────────────────────

    def _extract_request_level(self, raw: str, request: Dict) -> Dict[str, float]:
        f: Dict[str, float] = {}

        # 1. Request length
        f["request_length"] = float(len(raw))

        # 2. Number of parameters
        params = request.get("params") or {}
        f["num_params"] = float(len(params))

        # 3. Special character ratio
        specials = self._special_re.findall(raw)
        f["special_char_ratio"] = len(specials) / max(len(raw), 1)

        # 4. Suspicious keyword count
        raw_lower = raw.lower()
        f["suspicious_keywords"] = float(
            sum(1 for kw in config.SUSPICIOUS_KEYWORDS if kw in raw_lower)
        )

        # 5-6. Binary indicators
        f["has_sql_pattern"] = float(
            any(kw in raw_lower for kw in ["select", "union", "drop", "insert", "exec", "1=1", "or '"])
        )
        f["has_script_tag"] = float("<script" in raw_lower or "javascript:" in raw_lower)

        # 6.5. Payload entropy (NEW)
        f["payload_entropy"] = self._calculate_entropy(raw)

        return f

    def _calculate_entropy(self, s: str) -> float:
        if not s:
            return 0.0
        prob = [float(s.count(c)) / len(s) for c in dict.fromkeys(list(s))]
        entropy = -sum([p * math.log(p) / math.log(2.0) for p in prob])
        return entropy

    # ── Layer 2: Behavioral ────────────────────────────────────────────

    def _extract_behavioral(self, user_id: str, ip: str, request: Dict, timestamp: float) -> Dict[str, float]:
        f: Dict[str, float] = {}

        # 7-8. Sliding-window request rates
        f["request_rate_1m"] = self.redis.increment_request_count(user_id, timestamp, 60)
        f["request_rate_5m"] = self.redis.increment_request_count(user_id, timestamp, 300)

        # 9. Error rate over 5 minutes
        f["error_rate_5m"] = self.redis.get_error_rate(user_id, 300)

        # 10. Rate acceleration (1m burst vs 5m average)
        f["rate_acceleration"] = f["request_rate_1m"] - (f["request_rate_5m"] / 5.0)

        # 11. Time since last request from same IP
        last_ts = self.redis.get_last_request_time(ip)
        if last_ts is not None:
            f["time_delta"] = timestamp - last_ts
        else:
            f["time_delta"] = 0.0  # first request

        # 12. Failed-request ratio per IP
        f["fail_ratio"] = self.redis.get_ip_fail_ratio(ip)

        # 13. Unique endpoints accessed (HyperLogLog, 5-min window)
        f["unique_endpoints"] = float(
            self.redis.add_endpoint_access(user_id, request["endpoint"], 300)
        )

        # 14. Endpoint frequency (how many times this IP hit this endpoint)
        f["endpoint_freq"] = float(
            self.redis.track_endpoint_frequency(ip, request["endpoint"], 300)
        )

        # 15. IP entropy (diversity of source IPs in recent traffic)
        self.redis.track_recent_ip(ip, timestamp)
        recent_ips = self.redis.get_recent_ips()
        if len(recent_ips) >= 2:
            counts = Counter(recent_ips)
            total = sum(counts.values())
            probs = [c / total for c in counts.values()]
            f["ip_entropy"] = -sum(p * math.log2(p) for p in probs if p > 0)
        else:
            f["ip_entropy"] = 0.0

        return f

    # ── Layer 2.5: Statistical ─────────────────────────────────────────

    def _extract_statistical(self, user_id: str, ip: str, request: Dict, timestamp: float) -> Dict[str, float]:
        f: Dict[str, float] = {}

        # 16. Timing entropy
        intervals = self.redis.get_request_intervals(user_id, limit=20)
        if len(intervals) >= 3:
            bins = [0, 1, 5, 15, 60, np.inf]
            hist, _ = np.histogram(intervals, bins=bins)
            if hist.sum() > 0:
                probs = hist / hist.sum()
                # Custom Shannon entropy to avoid scipy dependency
                probs = probs[probs > 0]
                f["timing_entropy"] = -np.sum(probs * np.log2(probs))
            else:
                f["timing_entropy"] = 0.0
        else:
            f["timing_entropy"] = 0.0

        # 17. Interval coefficient of variation
        if len(intervals) >= 2:
            mean_iv = np.mean(intervals)
            std_iv = np.std(intervals)
            f["interval_cv"] = std_iv / (mean_iv + 1e-6)
        else:
            f["interval_cv"] = 0.0

        # 18. RPS z-score (vs EWMA baseline)
        current_rps = f.get("request_rate_1m", self.redis.increment_request_count(user_id, timestamp, 60))
        # We need request_rate_1m from behavioral — it may not be in f yet,
        # so we read it from Redis directly if needed
        rps_ewma = self.redis.update_ewma(user_id, "rps", current_rps, alpha=config.EWMA_ALPHA)
        f["rps_zscore"] = abs(rps_ewma["z_score"])

        # 19. EWMA deviation (absolute)
        f["ewma_diff"] = abs(current_rps - rps_ewma["mean"])

        # 20. Payload size z-score
        body = request.get("body", "")
        payload_size = float(len(str(body)))
        payload_ewma = self.redis.update_ewma(user_id, "payload_size", payload_size, alpha=config.EWMA_ALPHA)
        f["payload_zscore"] = abs(payload_ewma["z_score"])

        return f

    # ── Layer 3: Fingerprint + Sequence ────────────────────────────────

    def _extract_fingerprint(self, user_id: str, ip: str, request: Dict, timestamp: float) -> Dict[str, float]:
        f: Dict[str, float] = {}

        # 21. HTTP method encoding
        method_map = {"GET": 0, "POST": 1, "PUT": 2, "DELETE": 3, "PATCH": 4}
        f["http_method"] = float(method_map.get(request.get("method", "GET"), 0))

        # 22. User agent suspicion score
        ua = request.get("user_agent", "")
        f["user_agent_suspicion"] = self._analyze_user_agent(ua)

        # 23. Missing user agent (binary)
        f["missing_user_agent"] = 1.0 if not ua or ua.strip() == "" else 0.0

        # 24. IP-user cardinality
        ip_user_card = self.redis.update_ip_user_cardinality(ip, user_id)
        f["ip_user_cardinality"] = float(min(ip_user_card, 100))

        # 25. Failed auth sequence
        if request.get("status_code") == 401:
            failed_count = self.redis.track_failed_auth(ip, timestamp)
            f["failed_auth_sequence"] = float(min(failed_count, 10))
        else:
            failed_count = self.redis.client.zcard(f"auth_fail:{ip}") or 0
            f["failed_auth_sequence"] = float(min(failed_count, 10))

        # Track auth attempts for auth_fail_rate
        endpoint = request.get("endpoint", "")
        if "login" in endpoint.lower() or "auth" in endpoint.lower():
            is_failed = request.get("status_code", 200) in (401, 403)
            self.redis.increment_auth_attempt(ip, timestamp, failed=is_failed)

        return f

    # ── Layer 4: Advanced ──────────────────────────────────────────────

    def _extract_advanced(self, ip: str, raw: str, timestamp: float) -> Dict[str, float]:
        f: Dict[str, float] = {}

        # 26. Request similarity vs last request from same IP
        last_raw = self.redis.get_last_request_raw(ip)
        if last_raw and len(raw) > 0:
            f["request_similarity"] = SequenceMatcher(None, raw[:256], last_raw[:256]).ratio()
        else:
            f["request_similarity"] = 0.0

        # 27. Session duration
        self.redis.track_session_start(ip, timestamp)
        session_start = self.redis.get_session_start(ip)
        f["session_duration"] = (timestamp - session_start) if session_start else 0.0

        # 28. Burst indicator (binary)
        # We approximate RPS from the 1m count (count / 60 seconds)
        rps_key = f"user:*:requests:60s"  # We can't easily get this here
        # Instead, just check if recent requests are very close in time
        last_ts = self.redis.get_last_request_time(ip)
        if last_ts and (timestamp - last_ts) > 0:
            instant_rps = 1.0 / (timestamp - last_ts)
            f["burst"] = 1.0 if instant_rps > config.BURST_RPS_THRESHOLD else 0.0
        else:
            f["burst"] = 0.0

        # 29. Auth failure rate
        total_auth, failed_auth = self.redis.get_auth_stats(ip)
        f["auth_fail_rate"] = failed_auth / max(total_auth, 1)

        return f

    # ── Helpers ─────────────────────────────────────────────────────────

    def _build_raw_string(self, request: Dict) -> str:
        """Combine endpoint + params + body into a single string for payload analysis."""
        parts = [request.get("endpoint", "")]
        params = request.get("params") or {}
        if params:
            parts.append("&".join(f"{k}={v}" for k, v in params.items()))
        body = request.get("body", "")
        if body:
            parts.append(str(body))
        return " ".join(parts)

    def _analyze_user_agent(self, user_agent: str) -> float:
        if not user_agent:
            return 0.5

        ua_lower = user_agent.lower()
        bot_patterns = [
            "bot", "crawler", "spider", "scraper", "scrapy",
            "wget", "curl", "python-requests", "python-urllib",
            "java/", "go-http-client", "axios", "postman",
        ]

        for pattern in bot_patterns:
            if pattern in ua_lower:
                return 0.95

        if len(user_agent) < 20:
            return 0.7

        browser_indicators = ["mozilla", "chrome", "safari", "firefox", "edge"]
        has_browser = any(ind in ua_lower for ind in browser_indicators)
        if not has_browser:
            return 0.6

        return 0.0

    def _store_request_data(self, user_id: str, ip: str, request: Dict, raw: str, timestamp: float):
        """Persist state for future feature extraction."""
        # Update error counts
        if request.get("status_code", 200) >= 400:
            for window in config.SLIDING_WINDOWS:
                self.redis.increment_error_count(user_id, timestamp, window)

        # Track fail ratio per IP
        is_error = request.get("status_code", 200) >= 400
        self.redis.increment_ip_request(ip, timestamp, is_error=is_error)

        # Store request sequence for LSTM
        sequence_data = {
            "timestamp": timestamp,
            "endpoint": request["endpoint"],
            "method": request.get("method", "GET"),
            "status_code": request.get("status_code", 200),
        }
        self.redis.add_to_sequence(user_id, sequence_data, max_length=config.SEQUENCE_LENGTH)

        # Store last request raw (for similarity)
        self.redis.store_last_request_raw(ip, raw)

        # Store last request time (for time_delta)
        self.redis.set_last_request_time(ip, timestamp)

    # ── LSTM sequence features ─────────────────────────────────────────

    def extract_sequence_features_for_lstm(self, user_id: str) -> np.ndarray:
        """
        Returns a (SEQUENCE_LENGTH, 5) array for the LSTM.
        Dimensions: [method, status_code_norm, endpoint_hash, time_gap, is_error]
        """
        import json as _json

        key = f"user:{user_id}:sequence"
        sequence = self.redis.client.lrange(key, 0, -1)

        if not sequence:
            return np.zeros((config.SEQUENCE_LENGTH, 5), dtype=np.float32)

        sequence_data = [_json.loads(item) for item in sequence]

        method_map = {"GET": 0, "POST": 1, "PUT": 2, "DELETE": 3, "PATCH": 4}
        features_list = []

        for i, item in enumerate(sequence_data):
            # Time gap to previous request
            if i > 0:
                time_gap = item["timestamp"] - sequence_data[i - 1]["timestamp"]
                time_gap = min(time_gap / 60.0, 1.0)  # normalize to [0, 1] with 1-min cap
            else:
                time_gap = 0.0

            row = [
                method_map.get(item["method"], 0) / 4.0,
                item["status_code"] / 500.0,
                (hash(item["endpoint"]) % 1000) / 1000.0,
                time_gap,
                1.0 if item["status_code"] >= 400 else 0.0,
            ]
            features_list.append(row)

        # Pad to SEQUENCE_LENGTH
        while len(features_list) < config.SEQUENCE_LENGTH:
            features_list.insert(0, [0.0] * 5)

        features_list = features_list[-config.SEQUENCE_LENGTH:]
        return np.array(features_list, dtype=np.float32)

    # ── Feature normalization ──────────────────────────────────────────

    def normalize_features(self, features: Dict[str, float]) -> np.ndarray:
        """Convert feature dict → numpy array in the canonical order defined in config."""
        feature_array = np.array(
            [features.get(f, 0.0) for f in config.FEATURE_NAMES], dtype=np.float32
        )

        # Log-transform skewed count features
        skewed = ["request_rate_1m", "request_rate_5m", "unique_endpoints",
                  "endpoint_freq", "ip_user_cardinality", "request_length", "suspicious_keywords"]
        skewed_indices = [config.FEATURE_NAMES.index(n) for n in skewed if n in config.FEATURE_NAMES]
        feature_array[skewed_indices] = np.log1p(feature_array[skewed_indices])

        return feature_array
