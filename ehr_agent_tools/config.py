"""
Configuration for EHR Agent Tools
"""
import os
from pathlib import Path

# Knowledge base (medical textbooks) root directory
# Path from config.py (end/ehr_agent_tools/) to project root (EHRagent/)
KNOWLEDGE_BASE_PATH = os.path.join(
    Path(__file__).parent.parent,
    "textbooks"
)

# Vector database path for textbook embeddings
VECTOR_DB_PATH = os.path.join(
    Path(__file__).parent.parent,
    "textbook_vector_db"
)

# Embedding model - default to bge-m3, allow override via env var
EMBEDDING_MODEL = os.getenv("EHR_EMBEDDING_MODEL", "BAAI/bge-m3")

# Chunking configuration as specified in goal
CHUNK_SIZE = 512
CHUNK_OVERLAP = 10

# ============================================================================
# API Keys Configuration
# ============================================================================
# 您可以直接在这里设置所有的 API keys
# 如果同时设置了环境变量，环境变量会优先使用
# 
# 推荐：为了安全，建议使用环境变量而不是直接写在代码中
# 但如果需要，可以在这里直接填写
# ============================================================================

# OpenAI API 配置
# API endpoint: https://api2.aigcbest.top/v1
API_KEYS = {
    # OpenAI API Key (用于 LLM 调用)
    # 如果为空字符串，将从环境变量 OPENAI_API_KEY 读取
    "OPENAI_API_KEY": "sk-9JgiDqhzm0HS31hPVbDiXeGuOptSQf0J9dzVu2qEDsqgAcxv",  # 在这里填写您的 API key，例如: "sk-..."
    
    # OpenAI API Base URL
    # 如果为空字符串，将从环境变量 OPENAI_BASE_URL 读取，否则使用默认值
    "OPENAI_BASE_URL": "https://api2.aigcbest.top/v1",  # 在这里填写您的 API endpoint
    
    # Tavily API Key (用于网络搜索)
    # 如果为空字符串，将从环境变量 TAVILY_API_KEY 读取
    "TAVILY_API_KEY": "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",  # 在这里填写您的 Tavily API key
}

# 从配置字典或环境变量读取 API keys
# 优先级：环境变量 > API_KEYS 配置 > 默认值
def get_config(key: str, default: str = "") -> str:
    """获取配置值，优先级：环境变量 > API_KEYS > 默认值"""
    env_value = os.getenv(key)
    if env_value:
        return env_value
    config_value = API_KEYS.get(key, default)
    return config_value if config_value else default

OPENAI_API_KEY = get_config("OPENAI_API_KEY", "")
OPENAI_BASE_URL = get_config("OPENAI_BASE_URL", "https://api2.aigcbest.top/v1")
TAVILY_API_KEY = get_config("TAVILY_API_KEY", "")

# Default number of results
DEFAULT_N_RESULTS = 10

# Default model for agent (can be overridden via env var)
# Popular options: 'gpt-4o', 'gpt-4', 'gpt-3.5-turbo', 'claude-3-opus', etc.
DEFAULT_AGENT_MODEL = os.getenv("EHR_AGENT_MODEL", "DeepSeek-V3")

# ============================================================================
# Hugging Face Mirror Configuration (for AutoDL and other environments)
# ============================================================================
def setup_huggingface_mirror():
    """
    Setup Hugging Face mirror for faster downloads in China/AutoDL environments.
    This function tries multiple methods:
    1. Use AutoDL network turbo if available (sets http_proxy/https_proxy)
    2. Use HF mirror (hf-mirror.com) as fallback (sets HF_ENDPOINT)
    
    Reference: https://www.autodl.com/docs/network_turbo/
    """
    # Check if already configured
    if os.getenv("HF_ENDPOINT") or (os.getenv("http_proxy") and os.getenv("https_proxy")):
        return
    
    # Method 1: Try to use AutoDL network turbo
    try:
        import subprocess
        result = subprocess.run(
            'bash -c "source /etc/network_turbo && env | grep proxy"',
            shell=True,
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0 and result.stdout.strip():
            # Set proxy environment variables
            for line in result.stdout.splitlines():
                if '=' in line:
                    var, value = line.split('=', 1)
                    os.environ[var] = value
            print("✓ Using AutoDL network turbo for Hugging Face downloads")
            return
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
        pass
    
    # Method 2: Use HF mirror as fallback
    # Set HF_ENDPOINT to use hf-mirror.com
    # This works with huggingface_hub and sentence_transformers
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    print("✓ Using Hugging Face mirror (hf-mirror.com) for downloads")

