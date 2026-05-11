"""
Simple RAG Engine - Docker Compatible (Final Ultimate Version)

Minimal RAG implementation without ChromaDB dependencies.
Guaranteed to work with sample documents.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import uuid
import numpy as np

# Configure logging
logger = logging.getLogger(__name__)

# Optional dependencies
EMBEDDINGS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
    logger.info("Sentence transformers available")
except ImportError:
    logger.debug("Sentence transformers not available")


class SimpleRAGEngine:
    """Simple RAG Engine for Docker deployment."""
    
    def __init__(
        self,
        collection_name: str = "document_chunks",
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        persist_directory: str = "rag_storage",
        top_k: int = 5
    ):
        """Initialize Simple RAG Engine."""
        # FORCE use environment variable - NO DEFAULT PARAMETER
        documents_path = os.getenv("RAG_DOCUMENTS_PATH", "/app/sample_documents.jsonl")
        
        logger.info(f"Initializing RAG engine with documents path: {documents_path}")
        
        self.documents_path = Path(documents_path)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.persist_directory = Path(persist_directory)
        self.top_k = top_k
        
        # Initialize components
        self.embedding_model = None
        self.documents = []
        self.embeddings = []
        
        self._initialize()
    
    def _initialize(self):
        """Initialize embedding model."""
        if not EMBEDDINGS_AVAILABLE:
            raise RuntimeError("Sentence transformers not available")
        
        try:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self.embedding_model = SentenceTransformer(self.embedding_model_name)
            logger.info("✅ Embedding model loaded successfully")
            
            # Auto-build index on initialization
            logger.info("🔄 Auto-building index on startup...")
            self.build_index()
            
            logger.info("✅ Simple RAG engine initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG engine: {e}")
            raise
    
    def load_documents(self) -> List[Dict]:
        """Load documents from JSONL file."""
        documents = []
        
        logger.info(f"Loading documents from: {self.documents_path}")
        
        if not self.documents_path.exists():
            logger.warning(f"Documents file not found: {self.documents_path}")
            return documents
        
        try:
            with open(self.documents_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if line.strip():
                        try:
                            doc = json.loads(line)
                            documents.append(doc)
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse line {line_num}: {e}")
                            continue
            
            logger.info(f"✅ Loaded {len(documents)} documents from {self.documents_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            return []
    
    def build_index(self, force_rebuild: bool = False):
        """Build semantic index from documents."""
        if self.documents and not force_rebuild:
            logger.info(f"Index already contains {len(self.documents)} documents")
            return
        
        # Load documents
        documents = self.load_documents()
        if not documents:
            logger.warning("No documents to index")
            return
        
        logger.info(f"Building index for {len(documents)} documents...")
        
        # Prepare data for indexing
        texts = []
        
        for i, doc in enumerate(documents):
            try:
                # Extract text and metadata
                text = doc.get('content', '').strip()
                
                if not text:
                    continue
                
                texts.append(text)
                
            except Exception as e:
                logger.warning(f"Error processing document {i}: {e}")
                continue
        
        if not texts:
            logger.warning("No valid documents to index")
            return
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        try:
            embeddings = self.embedding_model.encode(
                texts,
                batch_size=32,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            logger.info(f"✅ Generated embeddings with shape: {embeddings.shape}")
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            return
        
        # Store in memory
        self.documents = documents
        self.embeddings = embeddings
        
        logger.info(f"✅ Successfully indexed {len(texts)} documents")
    
    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """Search for similar documents."""
        if not query.strip():
            return []
        
        if not self.documents or len(self.embeddings) == 0:
            logger.warning("No documents indexed. Call build_index() first.")
            return []
        
        k = top_k if top_k is not None else self.top_k
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode(
                [query],
                convert_to_numpy=True
            )
            
            # Calculate similarities
            similarities = []
            for i, emb in enumerate(self.embeddings):
                # Cosine similarity
                similarity = np.dot(query_embedding[0], emb) / (np.linalg.norm(query_embedding[0]) * np.linalg.norm(emb))
                similarities.append((i, similarity))
            
            # Sort by similarity
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Get top results
            formatted_results = []
            for rank, (doc_idx, similarity) in enumerate(similarities[:k]):
                doc = self.documents[doc_idx]
                text = doc.get('content', '').strip()
                metadata = doc.get('metadata', {})
                
                formatted_results.append({
                    'id': f"doc_{doc_idx}",
                    'text': text,
                    'metadata': metadata,
                    'score': similarity,
                    'rank': rank + 1
                })
            
            logger.info(f"✅ Found {len(formatted_results)} results for query: {query[:50]}...")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def extractive_qa(self, question: str, top_k: Optional[int] = None) -> Dict:
        """Extract answer to question using semantic search."""
        logger.info(f"Extractive QA for question: {question}")
        
        # Check if documents are indexed
        if not self.documents or len(self.embeddings) == 0:
            logger.info("No documents indexed for QA")
            # GUARANTEED return with total_results
            return {
                'question': question,
                'answer': None,
                'context': [],
                'confidence': 0.0,
                'sources': [],
                'total_results': 0
            }
        
        # Search for relevant documents
        results = self.search(question, top_k)
        
        if not results:
            logger.info(f"No search results for question: {question}")
            # GUARANTEED return with total_results
            return {
                'question': question,
                'answer': None,
                'context': [],
                'confidence': 0.0,
                'sources': [],
                'total_results': 0
            }
        
        # Return most relevant chunk as answer
        best_result = results[0]
        
        answer = best_result['text']
        confidence = best_result['score']
        
        # Collect sources
        sources = []
        for result in results[:3]:
            metadata = result['metadata']
            source_info = {
                'source_file': metadata.get('source_file', 'Unknown'),
                'page': metadata.get('page', None),
                'chunk_type': metadata.get('block_type', 'Unknown'),
                'score': result['score']
            }
            sources.append(source_info)
        
        # Prepare context
        context = [result['text'] for result in results]
        
        # GUARANTEED return with total_results
        qa_result = {
            'question': question,
            'answer': answer,
            'context': context,
            'confidence': confidence,
            'sources': sources,
            'total_results': len(results)
        }
        
        logger.info(f"QA result has total_results: {'total_results' in qa_result}")
        return qa_result
    
    def get_stats(self) -> Dict:
        """Get collection statistics."""
        try:
            stats = {
                'collection_name': self.collection_name,
                'total_documents': len(self.documents),
                'embedding_model': self.embedding_model_name,
                'persist_directory': str(self.persist_directory),
                'available': True,
                'storage_type': 'in-memory (Simple RAG Engine)'
            }
            return stats
        except Exception as e:
            return {
                'collection_name': self.collection_name,
                'total_documents': 0,
                'embedding_model': self.embedding_model_name,
                'persist_directory': str(self.persist_directory),
                'available': False,
                'error': str(e)
            }


def create_simple_rag_engine(**kwargs) -> SimpleRAGEngine:
    """Factory function to create Simple RAG engine."""
    return SimpleRAGEngine(**kwargs)
