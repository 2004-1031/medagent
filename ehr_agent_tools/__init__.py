"""
EHR Agent Tools - Tools for Electronic Health Record agent in smolagents framework
"""
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

from .dense_retrieval_tool import DenseRetrievalTool
from .sparse_retrieval_tool import SparseRetrievalTool
from .tavily_web_search_tool import TavilyWebSearchTool
from .structured_query_tool import StructuredQueryTool
from .evaluation import EHREvaluator, EHRJudge, load_test_dataset, load_test_dataset_from_jsonl
from .ehr_agent import EHRAgent

__all__ = [
    "DenseRetrievalTool",
    "SparseRetrievalTool", 
    "TavilyWebSearchTool",
    "StructuredQueryTool",
    "EHRAgent",
    "EHREvaluator",
    "EHRJudge",
    "load_test_dataset",
    "load_test_dataset_from_jsonl"
]

