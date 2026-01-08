"""
Redis caching layer for TruthLens predictions.
Caches review predictions to improve response time.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import redis
import hashlib
import json
from typing import Optional, Dict
import time


# ============================================================================
# REDIS CACHE CLASS
# ============================================================================

class RedisCache:
    """
    Redis-based caching system for prediction results.
    
    CONCEPT:
    - Hash review text → unique key
    - Check if key exists in Redis
    - If yes (cache hit) → return cached result (< 5ms)
    - If no (cache miss) → compute, cache, return
    
    WHY REDIS?
    - In-memory = super fast (< 1ms access)
    - TTL support = auto-expiry
    - Persistent = survives restarts
    - Production standard
    
    DESIGN DECISIONS:
    - TTL = 1 hour (predictions don't change, but reviews might update)
    - Hash function = MD5 (fast, collision rare for our use case)
    - Key prefix = "truthlens:" (namespace, easy to identify)
    """
    
    def __init__(
        self, 
        host: str = "localhost", 
        port: int = 6379, 
        db: int = 0,
        ttl: int = 3600  # 1 hour default
    ):
        """
        Initialize Redis connection.
        
        PARAMETERS:
        - host: Redis server address (default: localhost)
        - port: Redis port (default: 6379)
        - db: Redis database number (0-15, default: 0)
        - ttl: Time to live in seconds (default: 3600 = 1 hour)
        
        CONNECTION:
        decode_responses=True → Redis returns strings not bytes
        Makes JSON parsing easier
        """
        
        self.ttl = ttl
        self.key_prefix = "truthlens:"  # Namespace for our keys
        
        try:
            # Connect to Redis
            self.client = redis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=True,  # Return strings, not bytes
                socket_connect_timeout=5,  # 5 second timeout
                socket_timeout=5
            )
            
            # Test connection
            self.client.ping()
            print(f"✅ Redis connected: {host}:{port}")
            
        except redis.ConnectionError as e:
            print(f"❌ Redis connection failed: {e}")
            print("   Continuing without cache...")
            self.client = None  # Graceful degradation
    
    
    def _generate_key(self, review_text: str) -> str:
        """
        Generate unique cache key for review text.
        
        PROCESS:
        1. Lowercase + strip (normalize)
        2. Hash with MD5 (consistent, fast)
        3. Add prefix (namespace)
        
        EXAMPLE:
        "Great product!" → "truthlens:8f3a2c1b..."
        
        WHY MD5?
        - Fast (microseconds)
        - Consistent (same text = same hash)
        - Short (32 chars)
        - Collision rare for our dataset size
        
        NOTE: MD5 not for security, just for key generation
        """
        
        # Normalize: lowercase, strip whitespace
        normalized = review_text.lower().strip()
        
        # Hash to fixed-length key
        hash_obj = hashlib.md5(normalized.encode('utf-8'))
        hash_hex = hash_obj.hexdigest()
        
        # Add prefix
        return f"{self.key_prefix}{hash_hex}"
    
    
    def get(self, review_text: str) -> Optional[Dict]:
        """
        Get cached prediction for review.
        
        RETURNS:
        - Dict: Cached prediction if exists
        - None: Cache miss or Redis unavailable
        
        FLOW:
        1. Generate key from review text
        2. Check Redis for key
        3. If exists → parse JSON → return
        4. If not exists → return None
        """
        
        # Graceful degradation: no Redis = no cache
        if self.client is None:
            return None
        
        try:
            # Generate cache key
            key = self._generate_key(review_text)
            
            # Check Redis
            cached_value = self.client.get(key)
            
            if cached_value:
                # Cache hit! Parse JSON and return
                result = json.loads(cached_value)
                
                # Add cache metadata
                result['cached'] = True
                result['cache_key'] = key
                
                return result
            
            # Cache miss
            return None
            
        except (redis.RedisError, json.JSONDecodeError) as e:
            # Redis error or invalid JSON → treat as miss
            print(f"⚠️  Cache get error: {e}")
            return None
    
    
    def set(self, review_text: str, prediction_result: Dict) -> bool:
        """
        Cache prediction result.
        
        PARAMETERS:
        - review_text: Original review
        - prediction_result: Ensemble output dict
        
        PROCESS:
        1. Generate key
        2. Serialize result to JSON
        3. Store in Redis with TTL
        4. Return success status
        
        TTL (Time To Live):
        - After TTL expires, Redis auto-deletes key
        - Keeps cache fresh
        - Prevents stale predictions
        """
        
        # Graceful degradation
        if self.client is None:
            return False
        
        try:
            # Generate key
            key = self._generate_key(review_text)
            
            # Add timestamp to cached data
            cache_data = prediction_result.copy()
            cache_data['cached_at'] = time.time()
            
            # Serialize to JSON
            json_str = json.dumps(cache_data)
            
            # Store in Redis with TTL
            # ex=self.ttl → expires after ttl seconds
            self.client.set(key, json_str, ex=self.ttl)
            
            return True
            
        except (redis.RedisError, TypeError) as e:
            # Redis error or JSON serialization error
            print(f"⚠️  Cache set error: {e}")
            return False
    
    
    def delete(self, review_text: str) -> bool:
        """
        Delete cached prediction.
        
        USE CASE:
        - User reports wrong prediction
        - Need to force re-computation
        - Admin invalidation
        """
        
        if self.client is None:
            return False
        
        try:
            key = self._generate_key(review_text)
            deleted_count = self.client.delete(key)
            return deleted_count > 0
            
        except redis.RedisError as e:
            print(f"⚠️  Cache delete error: {e}")
            return False
    
    
    def clear_all(self) -> bool:
        """
        Clear all TruthLens cache entries.
        
        USE CASE:
        - Model updated (predictions will change)
        - Weights tuned (results different)
        - Testing/debugging
        
        PROCESS:
        - Find all keys with our prefix
        - Delete them in batch
        """
        
        if self.client is None:
            return False
        
        try:
            # Find all our keys (pattern matching)
            pattern = f"{self.key_prefix}*"
            keys = self.client.keys(pattern)
            
            if keys:
                # Delete all at once
                deleted_count = self.client.delete(*keys)
                print(f"✓ Cleared {deleted_count} cache entries")
                return True
            else:
                print("ℹ️  No cache entries to clear")
                return True
                
        except redis.RedisError as e:
            print(f"⚠️  Cache clear error: {e}")
            return False
    
    
    def get_stats(self) -> Dict:
        """
        Get cache statistics.
        
        RETURNS:
        {
            "total_keys": 1234,
            "memory_used": "2.5MB",
            "hit_rate": 0.85  (if available)
        }
        
        USE CASE:
        - Monitoring
        - Debugging
        - Performance analysis
        """
        
        if self.client is None:
            return {
                "status": "unavailable",
                "total_keys": 0
            }
        
        try:
            # Count our keys
            pattern = f"{self.key_prefix}*"
            keys = self.client.keys(pattern)
            
            # Get Redis info
            info = self.client.info("memory")
            
            return {
                "status": "connected",
                "total_keys": len(keys),
                "memory_used_bytes": info.get("used_memory", 0),
                "memory_used_human": info.get("used_memory_human", "N/A"),
                "ttl_seconds": self.ttl
            }
            
        except redis.RedisError as e:
            return {
                "status": "error",
                "error": str(e)
            }
    
    
    def health_check(self) -> bool:
        """
        Check if Redis is reachable.
        
        RETURNS: True if connected, False otherwise
        
        USE CASE: API health endpoint
        """
        
        if self.client is None:
            return False
        
        try:
            return self.client.ping()
        except redis.RedisError:
            return False


# ============================================================================
# SINGLETON INSTANCE (Optional)
# ============================================================================

# Global cache instance (can be initialized once)
_cache_instance: Optional[RedisCache] = None

def get_cache() -> RedisCache:
    """
    Get or create cache instance (singleton pattern).
    
    WHY SINGLETON?
    - Redis connection should be reused
    - Creating new connection for each request = slow
    - One connection pool for entire app
    """
    global _cache_instance
    
    if _cache_instance is None:
        _cache_instance = RedisCache()
    
    return _cache_instance


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

"""
USAGE:

# Initialize cache
cache = RedisCache()

# Or use singleton
cache = get_cache()

# Try to get cached result
result = cache.get("This product is amazing!")

if result:
    # Cache hit - return immediately
    return result
else:
    # Cache miss - compute prediction
    result = ensemble.analyze("This product is amazing!")
    
    # Cache for future requests
    cache.set("This product is amazing!", result)
    
    return result

# Statistics
stats = cache.get_stats()
print(f"Cached predictions: {stats['total_keys']}")

# Clear cache (e.g., after model update)
cache.clear_all()
"""