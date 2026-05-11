"""
Docker RAG Server

Simplified FastAPI server for Docker deployment without ChromaDB dependencies.
"""

import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from contextlib import asynccontextmanager
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    logger.info("🚀 Starting Docker RAG API Server...")
    
    # Initialize RAG router
    try:
        from api.rag_endpoints import router
        app.include_router(router)
        logger.info("✅ RAG endpoints loaded")
    except Exception as e:
        logger.error(f"RAG endpoints failed: {e}")
    
    # Initialize OCR router
    try:
        from api.enhanced_ocr_endpoints import router as enhanced_ocr_router
        app.include_router(enhanced_ocr_router)
        logger.info("✅ Enhanced OCR endpoints loaded")
    except Exception as e:
        logger.error(f"Enhanced OCR endpoints failed: {e}")
    
    # Fallback to basic OCR endpoints
    try:
        from api.ocr_endpoints import router as ocr_router
        app.include_router(ocr_router)
        logger.info("✅ Basic OCR endpoints loaded")
    except Exception as e:
        logger.error(f"Basic OCR endpoints failed: {e}")
    
    yield
    
    logger.info("🛑 Shutting down Docker RAG API Server...")

# Create FastAPI app
app = FastAPI(
    title="Docker RAG API Server",
    description="Semantic Search and Question Answering API (Docker Compatible)",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    logger.info(f"✅ Static files mounted from: {static_dir}")

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Docker RAG API Server",
        "version": "1.0.0",
        "description": "Semantic Search and Question Answering API (Docker Compatible)",
        "endpoints": {
            "search": "POST /rag/search - Semantic search",
            "qa": "POST /rag/qa - Question answering",
            "document": "GET /rag/documents/{document_id} - Get document info",
            "stats": "GET /rag/stats - System statistics",
            "health": "GET /rag/health - Health check",
            "rebuild": "POST /rag/rebuild-index - Rebuild search index"
        },
        "docs": "/docs - Swagger UI documentation",
        "redoc": "/redoc - ReDoc documentation",
        "web_interface": "/web - Document processing web interface",
        "test_page": "/test - Interactive testing page"
    }

# Static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Web interface endpoint
@app.get("/web")
async def web_interface():
    """Web interface for document processing."""
    web_file = Path(__file__).parent / "static" / "index.html"
    if web_file.exists():
        return FileResponse(web_file, media_type="text/html")
    else:
        return JSONResponse(
            status_code=404,
            content={"error": "Test page not found"}
        )

# Health check endpoint
@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {
        "status": "healthy",
        "rag_available": True,
        "total_documents": 0,
        "collection_name": "document_chunks"
    }

# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "type": "http_error",
                "code": exc.status_code,
                "message": exc.detail,
                "path": str(request.url.path)
            }
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "type": "internal_error",
                "code": 500,
                "message": "Internal server error",
                "path": str(request.url.path)
            }
        }
    )

# Run server
if __name__ == "__main__":
    uvicorn.run(
        "docker_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
