"""
Dense Retrieval Tool - Semantic search using bge-m3 embeddings and ChromaDB
Implements tool 1 from goal.md: 稠密检索 with bge-m3, chunk_size=512, overlap=10
Updated to use curated medical textbooks as the knowledge base.
"""
import os
import sys
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import pandas as pd
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from smolagents import Tool
from ehr_agent_tools.config import (
    KNOWLEDGE_BASE_PATH,
    VECTOR_DB_PATH,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEFAULT_N_RESULTS,
    setup_huggingface_mirror
)


class TextbookDenseRetriever:
    """Dense retriever for medical textbook knowledge base using bge-m3 embeddings"""
    
    def __init__(self):
        self.knowledge_base_path = KNOWLEDGE_BASE_PATH
        self.vector_db_path = VECTOR_DB_PATH
        self.chunk_size = CHUNK_SIZE
        self.chunk_overlap = CHUNK_OVERLAP
        self.embedding_model = None
        self.chroma_client = None
        self.collection = None
        self.is_initialized = False
        
    def _init_embedding_model(self):
        """Initialize bge-m3 embedding model"""
        # Setup Hugging Face mirror before loading model
        setup_huggingface_mirror()
        
        print(f"Loading embedding model: {EMBEDDING_MODEL}...")
        try:
            # SentenceTransformer automatically uses cached models if available
            # It only downloads if the model is not in the cache
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            print("✓ Embedding model loaded successfully.")
            print("  (Model is cached - won't download again on next run)")
        except Exception as e:
            # Fallback to a smaller, easier-to-download model
            fallback_model = os.getenv("EHR_EMBEDDING_MODEL_FALLBACK", "BAAI/bge-base-en-v1.5")
            print(f"\n⚠️  Failed to load '{EMBEDDING_MODEL}': {e}")
            print(f"Attempting fallback embedding model: {fallback_model}...")
            self.embedding_model = SentenceTransformer(fallback_model)
            print("✓ Fallback embedding model loaded successfully.")
            print("  (Model is cached - won't download again on next run)")
        
    def _init_vector_db(self):
        """Initialize ChromaDB vector database"""
        os.makedirs(self.vector_db_path, exist_ok=True)
        
        self.chroma_client = chromadb.PersistentClient(
            path=self.vector_db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Create or get collection
        try:
            self.collection = self.chroma_client.get_collection("textbook_dense_retrieval")
        except:
            self.collection = self.chroma_client.create_collection(
                name="textbook_dense_retrieval",
                metadata={"description": "Medical textbooks with bge-m3 embeddings, chunk_size=512, overlap=10"}
            )
    
    def _create_chunks(self, text: str) -> List[str]:
        """Split text into chunks with specified size and overlap"""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def _load_textbook_documents(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """Load medical textbook documents into a DataFrame"""
        base_path = Path(self.knowledge_base_path)
        
        if not base_path.exists():
            print(f"Warning: Knowledge base not found at {base_path}")
            return pd.DataFrame()
        
        records = []
        text_files = sorted(base_path.rglob("*.txt"))
        
        if not text_files:
            print(f"Warning: No textbook files found under {base_path}")
            return pd.DataFrame()
        
        # Apply sample size at document level if specified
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
        
        documents = pd.DataFrame(records)
        print(f"Loaded {len(documents)} textbook documents")
        return documents
    
    def build_index(self, sample_size: Optional[int] = 10000, rebuild: bool = False):
        """Build vector index from medical textbooks"""
        if not self.is_initialized:
            self._init_embedding_model()
            self._init_vector_db()
            self.is_initialized = True
        
        # Check if index already exists
        if self.collection.count() > 0 and not rebuild:
            print(f"Index already exists with {self.collection.count()} documents. Use rebuild=True to rebuild.")
            return
        
        # Load textbook documents
        documents_df = self._load_textbook_documents(sample_size=sample_size)
        if documents_df.empty:
            print("No textbook documents loaded. Cannot build index.")
            return
        
        # Process and chunk notes
        documents = []
        metadatas = []
        ids = []
        
        print(f"Processing {len(documents_df)} textbook documents with chunk_size={self.chunk_size}, overlap={self.chunk_overlap}...")
        
        for idx, doc in documents_df.iterrows():
            text = str(doc.get('TEXT', ''))
            if not text or len(text.strip()) < 50:
                continue
            
            # Create chunks
            chunks = self._create_chunks(text)
            
            for chunk_idx, chunk in enumerate(chunks):
                doc_id = f"textbook_{idx}_{chunk_idx}"
                documents.append(chunk)
                metadatas.append({
                    'source_file': doc.get('SOURCE_FILE', ''),
                    'language': doc.get('LANGUAGE', 'unknown'),
                    'chunk_index': chunk_idx,
                    'total_chunks': len(chunks)
                })
                ids.append(doc_id)
        
        if not documents:
            print("No documents to index.")
            return
        
        # Generate embeddings in batches
        print(f"Generating embeddings for {len(documents)} chunks using {EMBEDDING_MODEL}...")
        embedding_batch_size = 32
        embeddings = []
        
        for i in range(0, len(documents), embedding_batch_size):
            batch = documents[i:i+embedding_batch_size]
            batch_embeddings = self.embedding_model.encode(batch, show_progress_bar=True, batch_size=embedding_batch_size)
            embeddings.extend(batch_embeddings.tolist())
        
        # Add to vector database in batches (ChromaDB has a max batch size limit)
        # ChromaDB's max batch size is around 5000, so we use 5000 as a safe limit
        chroma_batch_size = 5000
        total_batches = (len(documents) + chroma_batch_size - 1) // chroma_batch_size
        
        print(f"Adding {len(documents)} documents to vector database in {total_batches} batches...")
        
        for batch_idx in range(0, len(documents), chroma_batch_size):
            batch_end = min(batch_idx + chroma_batch_size, len(documents))
            batch_docs = documents[batch_idx:batch_end]
            batch_embeddings = embeddings[batch_idx:batch_end]
            batch_metadatas = metadatas[batch_idx:batch_end]
            batch_ids = ids[batch_idx:batch_end]
            
            current_batch_num = (batch_idx // chroma_batch_size) + 1
            print(f"  Adding batch {current_batch_num}/{total_batches} ({len(batch_docs)} documents)...")
            
            self.collection.add(
                embeddings=batch_embeddings,
                documents=batch_docs,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
        
        print(f"Successfully built index with {self.collection.count()} documents")
    
    def search(self, query: str, n_results: int = DEFAULT_N_RESULTS) -> List[Dict[str, Any]]:
        """Search similar documents using dense retrieval"""
        if not self.is_initialized:
            self._init_embedding_model()
            self._init_vector_db()
            self.is_initialized = True
        
        # Check if index exists
        if self.collection.count() == 0:
            return [{
                'error': 'Index not built. Please call build_index() first.',
                'query': query
            }]
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Search in vector database
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=n_results
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                result = {
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'similarity_score': 1.0 - results['distances'][0][i] if 'distances' in results else None,
                    'id': results['ids'][0][i]
                }
                formatted_results.append(result)
        
        return formatted_results


class DenseRetrievalTool(Tool):
    """
    Dense retrieval tool for medical textbooks using bge-m3 embeddings
    
    This tool performs semantic search on curated medical textbooks using dense embeddings.
    It uses the bge-m3 model to generate embeddings and ChromaDB for vector similarity search.
    This tool is ideal for finding semantically similar clinical cases even when exact
    keyword matches are not present.
    
    Features:
    - Uses bge-m3 embedding model for semantic search
    - Chunk size: 512, overlap: 10
    - Returns 10 results by default
    """
    
    name = "textbook_dense_retrieval"
    description = (
        "Semantic search tool for curated medical textbooks using dense embeddings (bge-m3). "
        "Use this tool to search for medical concepts, diagnoses, treatments, or physiology information "
        "from a curated knowledge base of multilingual medical textbooks. The tool uses semantic similarity to find "
        "clinically relevant documents even if they don't contain exact keyword matches. "
        "Returns 10 results by default."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query describing what you want to find (e.g., 'patient with chest pain and shortness of breath', 'diabetes treatment protocols')"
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
        Initialize dense retrieval tool
        """
        super().__init__()
        self.retriever = None
    
    def setup(self):
        """Initialize the retriever"""
        if self.retriever is None:
            self.retriever = TextbookDenseRetriever()
        self.is_initialized = True
    
    def forward(self, query: str, n_results: int = None) -> str:
        """
        Perform dense retrieval search using semantic similarity
        
        Returns 10 results by default, ranked by semantic similarity to the query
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
            score = result.get('similarity_score', 0)
            
            formatted_output += f"=== Result {i} (Similarity: {score:.3f}) ===\n"
            formatted_output += f"Source File: {metadata.get('source_file', 'N/A')}\n"
            formatted_output += f"Language: {metadata.get('language', 'N/A')}\n"
            formatted_output += f"Content: {content}\n\n"
        
        return formatted_output
    
    def build_index(self, sample_size: Optional[int] = 10000, rebuild: bool = False):
        """Build the vector index (helper method for initialization)"""
        if not self.retriever:
            self.setup()
        self.retriever.build_index(sample_size=sample_size, rebuild=rebuild)

