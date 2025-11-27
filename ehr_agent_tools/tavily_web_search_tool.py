"""
Tavily Web Search Tool - Web search using Tavily API with RAG reranking
Implements tool 3 from goal.md: web 搜索工具 using Tavily web search api
Updated: Returns 10 snippets and uses RAG (dense retrieval) for reranking
"""
import os
import sys
from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from smolagents import Tool
from ehr_agent_tools.config import TAVILY_API_KEY, DEFAULT_N_RESULTS

try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    print("Warning: tavily-python package not installed. Install with: pip install tavily-python")


class TavilyWebSearchTool(Tool):
    """
    Web search tool using Tavily API for medical information with RAG reranking
    
    This tool uses the Tavily API to search the internet for up-to-date medical information,
    research papers, treatment guidelines, and current medical knowledge. 
    
    Updated features:
    - Returns 10 snippets by default
    - Uses RAG (dense retrieval) to rerank web search results for better relevance
    """
    
    name = "tavily_web_search"
    description = (
        "Web search tool using Tavily API to search the internet for up-to-date medical information, "
        "research papers, treatment guidelines, and current medical knowledge. "
        "Returns 10 snippets and uses RAG reranking for better relevance. "
        "Use this tool when you need information that might not be in the MIMIC database, "
        "such as latest treatment protocols, recent research findings, or general medical knowledge."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query to find information on the web (e.g., 'latest diabetes treatment guidelines 2024', 'COVID-19 symptoms')"
        },
        "n_results": {
            "type": "integer",
            "description": "[Optional parameter]: Number of results to return after reranking (default: 10)",
            "nullable": True,
        },
    }
    output_type = "string"
    
    def __init__(self, dense_retriever=None, enable_reranking=True):
        """
        Initialize web search tool
        
        Args:
            dense_retriever: Optional DenseRetrievalTool instance for reranking
            enable_reranking: Whether to enable RAG reranking (default: True)
        """
        super().__init__()
        self.client = None
        self.api_key = None
        self.dense_retriever = dense_retriever
        self.enable_reranking = enable_reranking
    
    def setup(self):
        """Initialize Tavily client"""
        if not TAVILY_AVAILABLE:
            raise ImportError(
                "tavily-python package not installed. Install with: pip install tavily-python"
            )
        
        self.api_key = TAVILY_API_KEY or os.getenv("TAVILY_API_KEY")
        if not self.api_key:
            raise ValueError(
                "TAVILY_API_KEY not found. Please set it as an environment variable or in config."
            )
        
        self.client = TavilyClient(api_key=self.api_key)
        self.is_initialized = True
    
    def _rerank_with_rag(self, query: str, web_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank web search results using RAG (dense retrieval)
        
        Args:
            query: Original search query
            web_results: List of web search results from Tavily
        
        Returns:
            Reranked list of results with RAG similarity scores
        """
        if not self.enable_reranking or not self.dense_retriever:
            return web_results
        
        try:
            # Prepare text snippets for reranking
            # Combine title and content for each result
            texts_to_rerank = []
            for result in web_results:
                title = result.get('title', '')
                content = result.get('content', '')
                combined_text = f"{title}\n{content}"[:1000]  # Limit length
                texts_to_rerank.append(combined_text)
            
            if not texts_to_rerank:
                return web_results
            
            # Get embedding model from dense retriever
            if not hasattr(self.dense_retriever, 'retriever') or not self.dense_retriever.retriever:
                # Try to setup if not initialized
                try:
                    self.dense_retriever.setup()
                except:
                    return web_results
            
            retriever = self.dense_retriever.retriever
            if not retriever.is_initialized:
                retriever._init_embedding_model()
            
            embedding_model = retriever.embedding_model
            
            # Generate embeddings for query and all texts
            query_embedding = embedding_model.encode([query])[0]
            text_embeddings = embedding_model.encode(texts_to_rerank)
            
            # Calculate cosine similarity
            query_norm = np.linalg.norm(query_embedding)
            similarities = []
            for text_emb in text_embeddings:
                text_norm = np.linalg.norm(text_emb)
                if query_norm > 0 and text_norm > 0:
                    similarity = np.dot(query_embedding, text_emb) / (query_norm * text_norm)
                else:
                    similarity = 0.0
                similarities.append(similarity)
            
            # Add RAG similarity scores to results and sort
            reranked_results = []
            for i, result in enumerate(web_results):
                result_copy = result.copy()
                result_copy['rag_similarity'] = float(similarities[i])
                # Combine Tavily score and RAG similarity (weighted average)
                tavily_score = result.get('score', 0.5)
                rag_score = similarities[i]
                # Weight: 40% Tavily, 60% RAG (RAG is more important for medical relevance)
                combined_score = 0.4 * tavily_score + 0.6 * rag_score
                result_copy['combined_score'] = combined_score
                reranked_results.append(result_copy)
            
            # Sort by combined score (descending)
            reranked_results.sort(key=lambda x: x['combined_score'], reverse=True)
            
            return reranked_results
            
        except Exception as e:
            # If reranking fails, return original results
            print(f"Warning: RAG reranking failed: {e}")
            return web_results
    
    def forward(self, query: str, n_results: int = None) -> str:
        """
        Perform web search using Tavily with RAG reranking
        
        Returns 10 snippets by default, reranked using RAG for better relevance
        """
        if not self.client:
            try:
                self.setup()
            except (ImportError, ValueError) as e:
                return f"Error initializing Tavily client: {str(e)}"
        
        # Default to 10 results (as specified)
        if n_results is None:
            n_results = 10
        
        try:
            # Perform search - get 10 results from Tavily
            response = self.client.search(
                query=query,
                max_results=10  # Always get 10 from Tavily for reranking
            )
            
            results = response.get('results', [])
            
            if not results:
                return f"No results found for query: {query}"
            
            # Rerank using RAG if enabled
            if self.enable_reranking and self.dense_retriever:
                results = self._rerank_with_rag(query, results)
            
            # Limit to requested number of results
            results = results[:n_results]
            
            # Format results as string
            formatted_output = f"Found {len(results)} web search results for query: '{query}'"
            if self.enable_reranking and self.dense_retriever:
                formatted_output += " (reranked with RAG)"
            formatted_output += "\n\n"
            
            for i, result in enumerate(results, 1):
                title = result.get('title', 'N/A')
                url = result.get('url', 'N/A')
                content = result.get('content', '')
                tavily_score = result.get('score', 0)
                rag_similarity = result.get('rag_similarity')
                combined_score = result.get('combined_score')
                
                # Truncate content if too long
                if len(content) > 500:
                    content = content[:500] + "..."
                
                formatted_output += f"=== Result {i} ===\n"
                formatted_output += f"Title: {title}\n"
                formatted_output += f"URL: {url}\n"
                if combined_score is not None:
                    formatted_output += f"Combined Score: {combined_score:.3f} (Tavily: {tavily_score:.3f}"
                    if rag_similarity is not None:
                        formatted_output += f", RAG: {rag_similarity:.3f}"
                    formatted_output += ")\n"
                elif tavily_score:
                    formatted_output += f"Relevance Score: {tavily_score:.3f}\n"
                formatted_output += f"Content: {content}\n\n"
            
            return formatted_output
            
        except Exception as e:
            return f"Error performing web search: {str(e)}"

