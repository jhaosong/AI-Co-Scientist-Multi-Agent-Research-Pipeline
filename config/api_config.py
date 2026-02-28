"""
API Configuration for AI Co-Scientist System
Based on zhizengzeng.com API
"""
import os

class APIConfig:
    """Configuration for the API connection"""
    
    # API credentials
    API_KEY = os.getenv("AICOSCIENTIST_API_KEY", "")
    BASE_URL = os.getenv("AICOSCIENTIST_BASE_URL", "https://api.zhizengzeng.com/v1/")
    MODEL = os.getenv("AICOSCIENTIST_MODEL", "glm-4-flash")
    
    # API parameters
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_MAX_TOKENS = 2000
    DEFAULT_TOP_P = 0.9
    
    # Rate limiting
    MAX_RETRIES = 5  # Increased retries
    RETRY_DELAY = 3  # Longer delay between retries (seconds)
    REQUEST_TIMEOUT = 180  # 3 minutes timeout for each request
    
    @classmethod
    def get_headers(cls):
        """Get API headers"""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cls.API_KEY}"
        }
    
    @classmethod
    def get_chat_url(cls):
        """Get chat completion endpoint URL"""
        return f"{cls.BASE_URL}chat/completions"
