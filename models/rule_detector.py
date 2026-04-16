from typing import Dict, Optional
from features.redis_client import RedisFeatureStore
import config


class RuleBasedDetector:
    def __init__(self):
        self.redis = RedisFeatureStore()
        self.thresholds = config.RULE_BASED_THRESHOLDS

    def detect(self, user_id: str, ip: str, features: Dict[str, float]) -> Dict:
        # ── Blacklist check (instant) ──────────────────────────────────
        if self.redis.is_blacklisted(ip, "ip"):
            return self._attack("blacklisted_ip", 1.0, "block", "blacklist")

        if self.redis.is_blacklisted(user_id, "user"):
            return self._attack("blacklisted_user", 1.0, "block", "blacklist")

        # ── Rate-based rules ───────────────────────────────────────────
        rate_1m = features.get("request_rate_1m", 0)
        if rate_1m > self.thresholds["requests_per_minute"]:
            return self._attack(
                f"rate_limit_1m_exceeded ({rate_1m:.0f} > {self.thresholds['requests_per_minute']})",
                0.95, "block", "rate_limit_1m",
            )

        rate_5m = features.get("request_rate_5m", 0)
        if rate_5m > self.thresholds["requests_per_5min"]:
            return self._attack(
                f"rate_limit_5m_exceeded ({rate_5m:.0f} > {self.thresholds['requests_per_5min']})",
                0.90, "rate_limit", "rate_limit_5m",
            )

        # ── Brute force / credential stuffing ──────────────────────────
        if features.get("failed_auth_sequence", 0) >= self.thresholds["failed_auth_per_hour"]:
            return self._attack(
                f"brute_force_detected ({features['failed_auth_sequence']:.0f} failed attempts)",
                0.92, "block", "brute_force",
            )

        # ── High error rate ────────────────────────────────────────────
        if features.get("error_rate_5m", 0) > self.thresholds["error_rate_threshold"]:
            return self._attack(
                f"high_error_rate ({features['error_rate_5m']:.2%} > {self.thresholds['error_rate_threshold']:.0%})",
                0.85, "rate_limit", "high_error_rate",
            )

        # ── Scraping / scanning ────────────────────────────────────────
        if features.get("unique_endpoints", 0) > self.thresholds["endpoint_diversity_threshold"]:
            return self._attack(
                f"scraping_detected ({features['unique_endpoints']:.0f} unique endpoints)",
                0.88, "rate_limit", "scraping",
            )

        # ── Credential stuffing (IP-based) ─────────────────────────────
        if features.get("ip_user_cardinality", 0) > 20:
            return self._attack(
                f"credential_stuffing ({features['ip_user_cardinality']:.0f} users from IP)",
                0.90, "block", "credential_stuffing",
            )

        # ── Bot user agent ─────────────────────────────────────────────
        if features.get("user_agent_suspicion", 0) > 0.8:
            return self._attack("bot_user_agent_detected", 0.88, "block", "bot_user_agent")

        # ── Request-level payload rules (NEW) ──────────────────────────
        if features.get("has_sql_pattern", 0) == 1.0 and features.get("suspicious_keywords", 0) >= 2:
            return self._attack(
                f"sql_injection_detected (keywords={features.get('suspicious_keywords', 0):.0f})",
                0.93, "block", "sqli",
            )

        if features.get("has_script_tag", 0) == 1.0:
            return self._attack("xss_payload_detected", 0.91, "block", "xss")

        if features.get("special_char_ratio", 0) > 0.25 and features.get("suspicious_keywords", 0) >= 1:
            return self._attack(
                f"injection_attempt (special_char_ratio={features.get('special_char_ratio', 0):.2f})",
                0.87, "rate_limit", "injection",
            )

        # ── High request similarity (bot pattern) ─────────────────────
        if features.get("request_similarity", 0) > 0.95 and features.get("request_rate_1m", 0) > 10:
            return self._attack(
                f"repetitive_bot_pattern (similarity={features.get('request_similarity', 0):.2f})",
                0.86, "rate_limit", "bot_pattern",
            )

        # ── All clear ──────────────────────────────────────────────────
        return {
            "is_attack": False,
            "confidence": 0.0,
            "reason": "passed_all_rules",
            "action": "allow",
            "rule": None,
        }

    def _attack(self, reason: str, confidence: float, action: str, rule: str) -> Dict:
        return {
            "is_attack": True,
            "confidence": confidence,
            "reason": reason,
            "action": action,
            "rule": rule,
        }

    def add_to_blacklist(self, identifier: str, identifier_type: str = "ip", duration: int = 86400):
        self.redis.add_to_blacklist(identifier, identifier_type, ttl=duration)

    def get_statistics(self) -> Dict:
        return {
            "detector": "rule_based",
            "rules": [
                "blacklist", "rate_limit_1m", "rate_limit_5m", "brute_force",
                "high_error_rate", "scraping", "credential_stuffing", "bot_user_agent",
                "sqli", "xss", "injection", "bot_pattern",
            ],
            "expected_precision": 0.94,
            "expected_recall": 0.72,
            "avg_latency_ms": 1.2,
        }
