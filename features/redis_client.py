import redis
import json
import numpy as np
import os
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import config


class RedisFeatureStore:
    def __init__(self):
        try:
            redis_url = os.getenv("REDIS_URL")
            if not redis_url and config.REDIS_HOST in {"localhost", "127.0.0.1"}:
                import fakeredis
                self.client = fakeredis.FakeRedis(decode_responses=True)
            elif redis_url:
                self.client = redis.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
            else:
                self.client = redis.Redis(
                    host=config.REDIS_HOST,
                    port=config.REDIS_PORT,
                    db=config.REDIS_DB,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
            self.client.ping()
        except Exception as e:
            print(f"Warning: Could not connect to Redis ({e}). Using FakeRedis.")
            import fakeredis
            self.client = fakeredis.FakeRedis(decode_responses=True)

    # ── Sliding-window request counts ──────────────────────────────────

    def increment_request_count(self, user_id: str, timestamp: float, window_seconds: int) -> int:
        key = f"user:{user_id}:requests:{window_seconds}s"
        pipe = self.client.pipeline()
        pipe.zadd(key, {str(timestamp): timestamp})
        pipe.zremrangebyscore(key, 0, timestamp - window_seconds)
        pipe.zcard(key)
        pipe.expire(key, window_seconds * 2)
        _, _, count, _ = pipe.execute()
        return count

    def increment_error_count(self, user_id: str, timestamp: float, window_seconds: int) -> int:
        key = f"user:{user_id}:errors:{window_seconds}s"
        pipe = self.client.pipeline()
        pipe.zadd(key, {str(timestamp): timestamp})
        pipe.zremrangebyscore(key, 0, timestamp - window_seconds)
        pipe.zcard(key)
        pipe.expire(key, window_seconds * 2)
        _, _, count, _ = pipe.execute()
        return count

    def get_error_rate(self, user_id: str, window_seconds: int) -> float:
        error_count = self.client.zcard(f"user:{user_id}:errors:{window_seconds}s") or 0
        total_count = self.client.zcard(f"user:{user_id}:requests:{window_seconds}s") or 1
        return error_count / total_count

    # ── Endpoint tracking ──────────────────────────────────────────────

    def add_endpoint_access(self, user_id: str, endpoint: str, window_seconds: int) -> int:
        key = f"user:{user_id}:endpoints:{window_seconds}s"
        self.client.pfadd(key, endpoint)
        self.client.expire(key, window_seconds * 2)
        return self.client.pfcount(key)

    def track_endpoint_frequency(self, ip: str, endpoint: str, window_seconds: int = 300) -> int:
        """Count how many times this IP hit this specific endpoint in the window."""
        key = f"ip:{ip}:ep:{endpoint}:{window_seconds}s"
        pipe = self.client.pipeline()
        pipe.incr(key)
        pipe.expire(key, window_seconds * 2)
        count, _ = pipe.execute()
        return count

    # ── Sequence tracking ──────────────────────────────────────────────

    def add_to_sequence(self, user_id: str, data: Dict, max_length: int = 10) -> List[Dict]:
        key = f"user:{user_id}:sequence"
        self.client.rpush(key, json.dumps(data))
        self.client.ltrim(key, -max_length, -1)
        self.client.expire(key, 3600)
        sequence = self.client.lrange(key, 0, -1)
        return [json.loads(item) for item in sequence]

    # ── Auth tracking ──────────────────────────────────────────────────

    def track_failed_auth(self, identifier: str, timestamp: float) -> int:
        key = f"auth_fail:{identifier}"
        pipe = self.client.pipeline()
        pipe.zadd(key, {str(timestamp): timestamp})
        pipe.zremrangebyscore(key, 0, timestamp - 3600)
        pipe.zcard(key)
        pipe.expire(key, 7200)
        _, _, count, _ = pipe.execute()
        return count

    def increment_auth_attempt(self, ip: str, timestamp: float, failed: bool = False) -> None:
        """Track total auth attempts and failures separately per IP."""
        total_key = f"ip:{ip}:auth_total"
        fail_key = f"ip:{ip}:auth_fail"
        pipe = self.client.pipeline()
        pipe.zadd(total_key, {f"{timestamp}": timestamp})
        pipe.zremrangebyscore(total_key, 0, timestamp - 3600)
        pipe.expire(total_key, 7200)
        if failed:
            pipe.zadd(fail_key, {f"{timestamp}": timestamp})
            pipe.zremrangebyscore(fail_key, 0, timestamp - 3600)
            pipe.expire(fail_key, 7200)
        pipe.execute()

    def get_auth_stats(self, ip: str) -> Tuple[int, int]:
        """Return (total_attempts, failed_attempts) for this IP in the last hour."""
        total = self.client.zcard(f"ip:{ip}:auth_total") or 0
        failed = self.client.zcard(f"ip:{ip}:auth_fail") or 0
        return total, failed

    # ── IP / User cardinality ──────────────────────────────────────────

    def update_ip_user_cardinality(self, ip: str, user_id: str) -> int:
        key = f"ip:{ip}:users"
        self.client.pfadd(key, user_id)
        self.client.expire(key, 3600)
        return self.client.pfcount(key)

    def update_user_ip_cardinality(self, user_id: str, ip: str) -> int:
        key = f"user:{user_id}:ips"
        self.client.pfadd(key, ip)
        self.client.expire(key, 3600)
        return self.client.pfcount(key)

    # ── User agent ─────────────────────────────────────────────────────

    def get_user_agent_history(self, user_id: str) -> Optional[str]:
        key = f"user:{user_id}:user_agent"
        return self.client.get(key)

    def set_user_agent(self, user_id: str, user_agent: str):
        key = f"user:{user_id}:user_agent"
        self.client.setex(key, 86400, user_agent)

    # ── EWMA ───────────────────────────────────────────────────────────

    def update_ewma(self, user_id: str, metric: str, value: float, alpha: float = 0.3) -> Dict[str, float]:
        mean_key = f"ewma:{user_id}:{metric}:mean"
        std_key = f"ewma:{user_id}:{metric}:std"
        current_mean = float(self.client.get(mean_key) or value)
        current_std = float(self.client.get(std_key) or 1.0)
        z_score = (value - current_mean) / (current_std + 1e-6)
        new_mean = alpha * value + (1 - alpha) * current_mean
        new_std = np.sqrt(alpha * (value - new_mean) ** 2 + (1 - alpha) * current_std ** 2)
        self.client.setex(mean_key, 3600, float(new_mean))
        self.client.setex(std_key, 3600, float(new_std))
        return {
            "mean": new_mean,
            "std": new_std,
            "z_score": z_score,
        }

    # ── Request intervals ──────────────────────────────────────────────

    def get_request_intervals(self, user_id: str, limit: int = 20) -> List[float]:
        key = f"user:{user_id}:requests:300s"
        timestamps = self.client.zrange(key, 0, -1, withscores=True)
        if len(timestamps) < 2:
            return []
        intervals = []
        for i in range(1, min(len(timestamps), limit)):
            interval = timestamps[i][1] - timestamps[i - 1][1]
            intervals.append(interval)
        return intervals

    # ── Time-delta (last request timestamp per IP) ─────────────────────

    def get_last_request_time(self, ip: str) -> Optional[float]:
        val = self.client.get(f"ip:{ip}:last_ts")
        return float(val) if val else None

    def set_last_request_time(self, ip: str, timestamp: float):
        self.client.setex(f"ip:{ip}:last_ts", 3600, str(timestamp))

    # ── Session tracking ───────────────────────────────────────────────

    def track_session_start(self, ip: str, timestamp: float):
        """Only sets if not already present (first request in session)."""
        key = f"ip:{ip}:session_start"
        self.client.setnx(key, str(timestamp))
        self.client.expire(key, config.SESSION_TTL)

    def get_session_start(self, ip: str) -> Optional[float]:
        val = self.client.get(f"ip:{ip}:session_start")
        return float(val) if val else None

    # ── Request similarity (store last raw body per IP) ────────────────

    def store_last_request_raw(self, ip: str, raw: str):
        key = f"ip:{ip}:last_raw"
        # Truncate to save memory (first 512 chars is enough for similarity)
        self.client.setex(key, 600, raw[:512])

    def get_last_request_raw(self, ip: str) -> Optional[str]:
        return self.client.get(f"ip:{ip}:last_raw")

    # ── Recent IPs (for IP entropy) ────────────────────────────────────

    def track_recent_ip(self, ip: str, timestamp: float):
        key = "global:recent_ips"
        pipe = self.client.pipeline()
        pipe.zadd(key, {ip: timestamp})
        pipe.zremrangebyscore(key, 0, timestamp - config.IP_ENTROPY_WINDOW)
        pipe.expire(key, config.IP_ENTROPY_WINDOW * 2)
        pipe.execute()

    def get_recent_ips(self) -> List[str]:
        """Return list of recent IPs (may contain duplicates for frequency)."""
        key = "global:recent_ips"
        # zrange returns unique members; we need counts, so use zrangebyscore
        members = self.client.zrange(key, 0, -1)
        return members if members else []

    # ── Fail ratio per IP ──────────────────────────────────────────────

    def increment_ip_request(self, ip: str, timestamp: float, is_error: bool = False):
        """Track total and failed requests per IP for fail_ratio."""
        total_key = f"ip:{ip}:total_reqs"
        fail_key = f"ip:{ip}:fail_reqs"
        pipe = self.client.pipeline()
        pipe.incr(total_key)
        pipe.expire(total_key, 900)
        if is_error:
            pipe.incr(fail_key)
            pipe.expire(fail_key, 900)
        pipe.execute()

    def get_ip_fail_ratio(self, ip: str) -> float:
        total = int(self.client.get(f"ip:{ip}:total_reqs") or 0)
        failed = int(self.client.get(f"ip:{ip}:fail_reqs") or 0)
        if total == 0:
            return 0.0
        return failed / total

    # ── Blacklist ──────────────────────────────────────────────────────

    def is_blacklisted(self, identifier: str, identifier_type: str = "ip") -> bool:
        key = f"{identifier_type}:blacklist"
        return self.client.sismember(key, identifier)

    def add_to_blacklist(self, identifier: str, identifier_type: str = "ip", ttl: int = 86400):
        key = f"{identifier_type}:blacklist"
        self.client.sadd(key, identifier)
        self.client.expire(key, ttl)

    def flush_all(self):
        self.client.flushdb()
