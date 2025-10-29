"""
Caching utilities for API responses
"""

from diskcache import Cache
from functools import wraps
import hashlib
import json

# Initialize cache
cache = Cache('.cache')

def cache_api_response(ttl=3600):  # 1 hour cache by default
    """Decorator to cache API responses"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache key from function name and arguments
            cache_key = f"{func.__name__}_{hashlib.md5(json.dumps((args, kwargs), sort_keys=True).encode()).hexdigest()}"
            
            # Try to get from cache
            result = cache.get(cache_key)
            if result is not None:
                return result
            
            # If not in cache, call function and cache result
            result = func(*args, **kwargs)
            cache.set(cache_key, result, expire=ttl)
            return result
        return wrapper
    return decorator