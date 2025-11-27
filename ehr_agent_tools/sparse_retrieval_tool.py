"""
Sparse Retrieval Tool - BM25/Keyword matching search over medical textbooks
Implements tool 2 from goal.md: 稀疏检索 with BM25/keyword matching
"""
import os
import sys
from typing import List, Dict, Any, Optional
import pandas as pd
from pathlib import Path
import re
from collections import Counter
import math

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from smolagents import Tool
from ehr_agent_tools.config import (
    KNOWLEDGE_BASE_PATH,
    DEFAULT_N_RESULTS
)


class BM25Retriever:
    """BM25 retriever for medical textbook knowledge base"""
    
    def __init__(self):
        self.knowledge_base_path = KNOWLEDGE_BASE_PATH
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.doc_freqs = {}  # Term -> document frequency
        self.idf = {}  # Term -> IDF score
        self.doc_lengths = []  # Document lengths
        self.avg_doc_length = 0
        self.is_initialized = False
        
        # BM25 parameters
        self.k1 = 1.5  # Term frequency saturation parameter
        self.b = 0.75  # Length normalization parameter
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        # Convert to lowercase and split on non-word characters
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def _build_index(self, docs_df: pd.DataFrame):
        """Build BM25 index from textbook passages"""
        print(f"Building BM25 index from {len(docs_df)} textbook documents...")
        
        self.documents = []
        self.metadatas = []
        self.ids = []
        self.doc_freqs = {}
        self.doc_lengths = []
        
        # Process each document
        for idx, doc in docs_df.iterrows():
            text = str(doc.get('TEXT', ''))
            if not text or len(text.strip()) < 50:
                continue
            
            # Tokenize document
            tokens = self._tokenize(text)
            self.documents.append(text)
            self.doc_lengths.append(len(tokens))
            
            self.metadatas.append({
                'source_file': doc.get('SOURCE_FILE', ''),
                'language': doc.get('LANGUAGE', 'unknown')
            })
            self.ids.append(f"textbook_{idx}")
            
            # Count term frequencies and document frequencies
            term_freq = Counter(tokens)
            for term in term_freq.keys():
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
        
        # Calculate average document length
        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)
        
        # Calculate IDF scores
        n_docs = len(self.documents)
        for term, df in self.doc_freqs.items():
            # IDF = log((N - df + 0.5) / (df + 0.5))
            self.idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        
        print(f"Built BM25 index with {n_docs} documents, {len(self.doc_freqs)} unique terms")
        self.is_initialized = True
    
    def _load_textbook_documents(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """Load textbook documents into a DataFrame"""
        base_path = Path(self.knowledge_base_path)
        
        if not base_path.exists():
            print(f"Warning: Knowledge base not found at {base_path}")
            return pd.DataFrame()
        
        records = []
        text_files = sorted(base_path.rglob("*.txt"))
        
        if not text_files:
            print(f"Warning: No textbook files found under {base_path}")
            return pd.DataFrame()
        
        if sample_size is not None:
            text_files = text_files[:sample_size]
        
        for file_path in text_files:
            try:
                content = file_path.read_text(encoding='utf-8')
            except UnicodeDecodeError:
                content = file_path.read_text(encoding='utf-8', errors='ignore')
            
            relative_path = file_path.relative_to(base_path)
            language = relative_path.parts[0] if len(relative_path.parts) > 1 else "unknown"
            
            records.append({
                'TEXT': content,
                'SOURCE_FILE': str(relative_path),
                'LANGUAGE': language
            })
        
        docs_df = pd.DataFrame(records)
        print(f"Loaded {len(docs_df)} textbook documents")
        return docs_df
    
    def build_index(self, sample_size: Optional[int] = 10000, rebuild: bool = False):
        """Build BM25 index"""
        if self.is_initialized and not rebuild:
            print(f"Index already exists with {len(self.documents)} documents. Use rebuild=True to rebuild.")
            return
        
        docs_df = self._load_textbook_documents(sample_size=sample_size)
        if docs_df.empty:
            print("No textbook documents loaded. Cannot build index.")
            return
        
        self._build_index(docs_df)
    
    def _calculate_bm25_score(self, query_terms: List[str], doc_idx: int) -> float:
        """Calculate BM25 score for a document"""
        score = 0.0
        doc_tokens = self._tokenize(self.documents[doc_idx])
        term_freq = Counter(doc_tokens)
        doc_length = self.doc_lengths[doc_idx]
        
        for term in query_terms:
            if term not in self.idf:
                continue
            
            # Term frequency in document
            tf = term_freq.get(term, 0)
            
            # BM25 formula
            numerator = self.idf[term] * tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
            
            score += numerator / denominator if denominator > 0 else 0
        
        return score
    
    def search(self, query: str, n_results: int = DEFAULT_N_RESULTS) -> List[Dict[str, Any]]:
        """Search using BM25"""
        if not self.is_initialized or len(self.documents) == 0:
            return [{
                'error': 'Index not built. Please call build_index() first.',
                'query': query
            }]
        
        # Tokenize query
        query_terms = self._tokenize(query)
        if not query_terms:
            return []
        
        # Calculate BM25 scores for all documents
        scores = []
        for doc_idx in range(len(self.documents)):
            score = self._calculate_bm25_score(query_terms, doc_idx)
            scores.append((score, doc_idx))
        
        # Sort by score (descending)
        scores.sort(reverse=True, key=lambda x: x[0])
        
        # Return top n results
        results = []
        for score, doc_idx in scores[:n_results]:
            if score > 0:  # Only return documents with positive scores
                result = {
                    'content': self.documents[doc_idx],
                    'metadata': self.metadatas[doc_idx],
                    'bm25_score': score,
                    'id': self.ids[doc_idx]
                }
                results.append(result)
        
        return results


class SparseRetrievalTool(Tool):
    """
    Sparse retrieval tool using BM25 for keyword matching in medical textbooks
    
    This tool performs keyword-based search on curated medical textbooks using the BM25 algorithm.
    It uses exact keyword matching and term frequency to rank documents. This tool is
    complementary to dense retrieval and works well for exact term matching, medical codes,
    and specific keyword searches.
    
    Features:
    - Uses BM25 algorithm for keyword-based retrieval
    - Returns 10 results by default
    - Ideal for exact term matching and medical codes
    """
    
    name = "textbook_sparse_retrieval"
    description = (
        "Keyword-based search tool for medical textbooks using BM25 algorithm. "
        "Use this tool when you need exact keyword matches or when searching for specific "
        "medical terms, codes, or phrases. This is complementary to dense retrieval and "
        "works well for exact term matching. Returns 10 results by default."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query with keywords or specific terms to find (e.g., 'chest pain', 'diabetes ICD9', 'aspirin')"
        },
        "n_results": {
            "type": "integer",
            "description": "[Optional parameter]: Number of results to return (default: 10)",
            "nullable": True,
        },
    }
    output_type = "string"
    
    def __init__(self):
        """
        Initialize sparse retrieval tool
        """
        super().__init__()
        self.retriever = None
    
    def setup(self):
        """Initialize the retriever"""
        if self.retriever is None:
            self.retriever = BM25Retriever()
        self.is_initialized = True
    
    def forward(self, query: str, n_results: int = None) -> str:
        """
        Perform BM25 search using keyword matching
        
        Returns 10 results by default, ranked by BM25 score
        """
        if not self.retriever:
            self.setup()
        
        if n_results is None:
            n_results = DEFAULT_N_RESULTS
        
        results = self.retriever.search(query, n_results=n_results)
        
        if not results:
            return f"No results found for query: {query}"
        
        if 'error' in results[0]:
            return results[0]['error']
        
        # Format results as string
        formatted_output = f"Found {len(results)} results for query: '{query}'\n\n"
        
        for i, result in enumerate(results, 1):
            content = result['content'][:500] + "..." if len(result['content']) > 500 else result['content']
            metadata = result['metadata']
            score = result.get('bm25_score', 0)
            
            formatted_output += f"=== Result {i} (BM25 Score: {score:.3f}) ===\n"
            formatted_output += f"Source File: {metadata.get('source_file', 'N/A')}\n"
            formatted_output += f"Language: {metadata.get('language', 'N/A')}\n"
            formatted_output += f"Content: {content}\n\n"
        
        return formatted_output
    
    def build_index(self, sample_size: Optional[int] = 10000, rebuild: bool = False):
        """Build the BM25 index"""
        if not self.retriever:
            self.setup()
        self.retriever.build_index(sample_size=sample_size, rebuild=rebuild)

