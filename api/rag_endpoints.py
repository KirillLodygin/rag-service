"""
Docker RAG API Endpoints

Simplified FastAPI endpoints for Docker deployment without ChromaDB dependencies.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
import time

# Configure logging
logger = logging.getLogger(__name__)

# Import Simple RAG Engine
try:
    from core.rag_engine_simple import create_simple_rag_engine
    SIMPLE_RAG_AVAILABLE = True
    logger.info("Simple RAG engine available")
except ImportError:
    SIMPLE_RAG_AVAILABLE = False
    logger.warning("Simple RAG engine not available")

# Pydantic models
class SearchRequest(BaseModel):
    query: str = Field(..., description="Search query text", min_length=1)
    top_k: Optional[int] = Field(5, description="Number of results to return", ge=1, le=50)

class SearchResult(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]
    score: float
    rank: int

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int
    processing_time_ms: Optional[float] = None

class QARequest(BaseModel):
    question: str = Field(..., description="Question to answer", min_length=1)
    top_k: Optional[int] = Field(5, description="Number of relevant chunks to consider", ge=1, le=50)

class SourceInfo(BaseModel):
    source_file: str
    page: Optional[str] = None
    chunk_type: Optional[str] = None
    score: float

class QAResponse(BaseModel):
    question: str
    answer: Optional[str]
    context: List[str]
    confidence: float
    sources: List[SourceInfo]
    total_results: int
    processing_time_ms: Optional[float] = None

class StatsResponse(BaseModel):
    collection_name: str
    total_documents: int
    embedding_model: str
    persist_directory: str
    available: bool
    storage_type: str
    error: Optional[str] = None

class DocumentChunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]

class DocumentInfo(BaseModel):
    source_file: str
    chunks: List[DocumentChunk]
    total_chunks: int
    file_types: List[str]

class DocumentResponse(BaseModel):
    document_id: str
    document_info: Optional[DocumentInfo]
    available: bool
    error: Optional[str] = None

# Create router
router = APIRouter(prefix="/rag", tags=["RAG"])

# Global RAG engine instance
rag_engine = None

def get_rag_engine():
    """Get or create Simple RAG engine instance."""
    global rag_engine
    
    if not SIMPLE_RAG_AVAILABLE:
        raise HTTPException(status_code=503, detail="Simple RAG engine not available")
    
    if rag_engine is None:
        try:
            # Try Simple RAG engine first (most compatible)
            from core.rag_engine_simple import create_simple_rag_engine
            rag_engine = create_simple_rag_engine()
            # Index is built automatically in _initialize()
            logger.info("Simple RAG engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Simple RAG engine: {e}")
            raise HTTPException(status_code=503, detail=f"RAG engine initialization failed: {str(e)}")
    
    return rag_engine

@router.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """Search for similar documents using semantic search."""
    start_time = time.time()
    
    try:
        rag = get_rag_engine()
        
        # Perform search
        results = rag.search(request.query, request.top_k)
        
        # Format results
        formatted_results = []
        for result in results:
            formatted_result = SearchResult(
                id=result['id'],
                text=result['text'],
                metadata=result['metadata'],
                score=result['score'],
                rank=result['rank']
            )
            formatted_results.append(formatted_result)
        
        processing_time = (time.time() - start_time) * 1000
        
        response = SearchResponse(
            query=request.query,
            results=formatted_results,
            total_results=len(formatted_results),
            processing_time_ms=processing_time
        )
        
        logger.info(f"Search completed: query='{request.query[:50]}...', results={len(formatted_results)}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@router.post("/qa", response_model=QAResponse)
async def answer_question(request: QARequest):
    """Answer a question using extractive QA."""
    start_time = time.time()
    
    try:
        rag = get_rag_engine()
        
        # Perform QA
        logger.info(f"Starting QA for question: {request.question}")
        qa_result = rag.extractive_qa(request.question, request.top_k)
        logger.info(f"QA result type: {type(qa_result)}, content: {qa_result}")
        
        # Check if QA result is valid
        if not qa_result:
            logger.error("QA result is None or empty")
            return QAResponse(
                question=request.question,
                answer=None,
                context=[],
                confidence=0.0,
                sources=[],
                total_results=0,
                processing_time_ms=processing_time
            )
        
        if 'total_results' not in qa_result:
            logger.error(f"QA result missing 'total_results' key. Keys: {list(qa_result.keys())}")
            return QAResponse(
                question=request.question,
                answer=None,
                context=[],
                confidence=0.0,
                sources=[],
                total_results=0,
                processing_time_ms=processing_time
            )
        
        # Format sources
        formatted_sources = []
        for source in qa_result.get('sources', []):
            formatted_source = SourceInfo(
                source_file=source.get('source_file', 'Unknown'),
                page=str(source.get('page')) if source.get('page') is not None else None,
                chunk_type=source.get('chunk_type'),
                score=source.get('score', 0.0)
            )
            formatted_sources.append(formatted_source)
        
        processing_time = (time.time() - start_time) * 1000
        
        response = QAResponse(
            question=qa_result.get('question', request.question),
            answer=qa_result.get('answer'),
            context=qa_result.get('context', []),
            confidence=qa_result.get('confidence', 0.0),
            sources=formatted_sources,
            total_results=qa_result.get('total_results', 0),
            processing_time_ms=processing_time
        )
        
        logger.info(f"QA completed: question='{request.question[:50]}...', confidence={qa_result.get('confidence', 0.0):.3f}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"QA failed: {e}")
        raise HTTPException(status_code=500, detail=f"QA failed: {str(e)}")

@router.get("/documents/{document_id:path}", response_model=DocumentResponse)
async def get_document(document_id: str):
    """Get document metadata and chunks by source file name."""
    start_time = time.time()
    
    try:
        rag = get_rag_engine()
        
        # Search for documents with matching source file
        all_docs = []
        for i, doc in enumerate(rag.documents):
            metadata = doc.get('metadata', {})
            if metadata.get('source_file') == document_id:
                all_docs.append((i, doc))
        
        if not all_docs:
            return DocumentResponse(
                document_id=document_id,
                document_info=None,
                available=False,
                error=f"Document '{document_id}' not found"
            )
        
        # Format chunks
        chunks = []
        file_types = set()
        
        for doc_idx, doc in all_docs:
            text = doc.get('content', '').strip()
            metadata = doc.get('metadata', {})
            
            chunk = DocumentChunk(
                id=f"doc_{doc_idx}",
                text=text,
                metadata=metadata
            )
            chunks.append(chunk)
            
            # Collect file types
            block_type = metadata.get('block_type', 'unknown')
            file_types.add(block_type)
        
        # Create document info
        document_info = DocumentInfo(
            source_file=document_id,
            chunks=chunks,
            total_chunks=len(chunks),
            file_types=list(file_types)
        )
        
        logger.info(f"Document retrieved: {document_id}, chunks: {len(chunks)}")
        
        return DocumentResponse(
            document_id=document_id,
            document_info=document_info,
            available=True
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document retrieval failed: {e}")
        return DocumentResponse(
            document_id=document_id,
            document_info=None,
            available=False,
            error=str(e)
        )

@router.get("/stats", response_model=StatsResponse)
async def get_rag_stats():
    """Get RAG system statistics."""
    try:
        rag = get_rag_engine()
        stats = rag.get_stats()
        
        response = StatsResponse(
            collection_name=stats['collection_name'],
            total_documents=stats['total_documents'],
            embedding_model=stats['embedding_model'],
            persist_directory=stats['persist_directory'],
            available=stats['available'],
            storage_type=stats.get('storage_type', 'unknown'),
            error=stats.get('error')
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Stats failed: {e}")
        raise HTTPException(status_code=500, detail=f"Stats failed: {str(e)}")

@router.post("/rebuild-index")
async def rebuild_index():
    """Rebuild the RAG index."""
    try:
        rag = get_rag_engine()
        
        # Get current stats
        old_stats = rag.get_stats()
        old_count = old_stats['total_documents']
        
        # Rebuild index
        rag.build_index(force_rebuild=True)
        
        # Get new stats
        new_stats = rag.get_stats()
        new_count = new_stats['total_documents']
        
        logger.info(f"Index rebuilt: {old_count} -> {new_count} documents")
        
        return {
            "message": "Index rebuilt successfully",
            "previous_documents": old_count,
            "current_documents": new_count,
            "collection_name": new_stats['collection_name'],
            "embedding_model": new_stats['embedding_model']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Index rebuild failed: {e}")
        raise HTTPException(status_code=500, detail=f"Index rebuild failed: {str(e)}")

@router.get("/health")
async def health_check():
    """Health check endpoint for RAG system."""
    try:
        if not SIMPLE_RAG_AVAILABLE:
            return {"status": "unhealthy", "reason": "Simple RAG engine not available"}
        
        rag = get_rag_engine()
        stats = rag.get_stats()
        
        if stats['available']:
            return {
                "status": "healthy",
                "collection_name": stats['collection_name'],
                "total_documents": stats['total_documents'],
                "embedding_model": stats['embedding_model'],
                "storage_type": stats.get('storage_type', 'unknown')
            }
        else:
            return {
                "status": "unhealthy",
                "reason": "RAG engine not available",
                "total_documents": stats['total_documents']
            }
            
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "reason": str(e)
        }
