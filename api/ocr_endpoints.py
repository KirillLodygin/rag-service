"""
Docker OCR API Endpoints

OCR endpoints for Docker deployment with proper error handling.
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
import time
import os
from pathlib import Path

# Configure logging
logger = logging.getLogger(__name__)

# OCR dependencies
OCR_AVAILABLE = False

try:
    from core.data_ingestion import DataIngestionEngine
    OCR_AVAILABLE = True
    logger.info("Data ingestion engine available")
except ImportError:
    logger.warning("Data ingestion engine not available")

# Pydantic models
class OCRRequest(BaseModel):
    """OCR processing request."""
    ocr_engine: str = Field("tesseract", description="OCR engine to use")
    ocr_dpi: int = Field(150, description="DPI for image processing")
    ocr_languages: List[str] = Field(["rus", "eng"], description="OCR languages")
    ocr_confidence: float = Field(0.5, description="Confidence threshold")
    enable_layout: bool = Field(False, description="Enable layout detection")

class OCRResult(BaseModel):
    """OCR processing result."""
    success: bool
    message: str
    total_files: int
    processed_files: int
    processing_time_ms: Optional[float] = None
    error: Optional[str] = None

class FileInfo(BaseModel):
    """File information."""
    filename: str
    size: int
    content_type: str
    pages: int
    ocr_engine: str
    processing_time_ms: float

class ProcessedDocument(BaseModel):
    """Processed document information."""
    filename: str
    total_chunks: int
    ocr_engine: str
    processing_time_ms: float
    file_info: FileInfo

# Create router
router = APIRouter(prefix="/ocr", tags=["OCR"])

@router.post("/process", response_model=OCRResult)
async def process_documents(request: OCRRequest):
    """
    Process documents using OCR.
    
    Args:
        request: OCR processing request
    
    Returns:
        OCR processing result
    """
    start_time = time.time()
    
    try:
        if not OCR_AVAILABLE:
            return OCRResult(
                success=False,
                message="OCR engine not available",
                total_files=0,
                processed_files=0,
                error="Data ingestion engine not available"
            )
        
        # Initialize OCR engine
        engine = DataIngestionEngine(
            raw_dir="uploads",
            processed_dir="processed",
            ocr_engine=request.ocr_engine,
            ocr_dpi=request.ocr_dpi,
            ocr_languages=request.ocr_languages,
            ocr_confidence=request.ocr_confidence,
            enable_layout=request.enable_layout
        )
        
        # Get uploaded files
        uploads_dir = Path("uploads")
        if not uploads_dir.exists():
            uploads_dir.mkdir(parents=True)
        
        uploaded_files = list(uploads_dir.glob("*"))
        total_files = len(uploaded_files)
        
        if total_files == 0:
            return OCRResult(
                success=False,
                message="No files found in uploads directory",
                total_files=0,
                processed_files=0,
                error="No files to process"
            )
        
        processed_files = 0
        processed_docs = []
        
        # Process each file
        for file_path in uploaded_files:
            try:
                logger.info(f"Processing file: {file_path.name}")
                
                # Process file
                chunks = engine.process_single_file(str(file_path))
                
                if chunks:
                    processed_files += 1
                    
                    # Get file info
                    file_stat = file_path.stat()
                    
                    file_info = FileInfo(
                        filename=file_path.name,
                        size=file_stat.st_size,
                        content_type=file_path.suffix.lower(),
                        pages=len(chunks),
                        ocr_engine=request.ocr_engine,
                        processing_time_ms=0.0  # Will be updated below
                    )
                    
                    processed_doc = ProcessedDocument(
                        filename=file_path.name,
                        total_chunks=len(chunks),
                        ocr_engine=request.ocr_engine,
                        processing_time_ms=0.0,  # Will be updated below
                        file_info=file_info
                    )
                    
                    processed_docs.append(processed_doc)
                    
                    logger.info(f"✅ Processed {file_path.name}: {len(chunks)} chunks")
                else:
                    logger.warning(f"⚠️ No chunks extracted from {file_path.name}")
                
            except Exception as e:
                logger.error(f"Error processing {file_path.name}: {e}")
                continue
        
        processing_time = (time.time() - start_time) * 1000
        
        return OCRResult(
            success=True,
            message=f"Successfully processed {processed_files}/{total_files} files",
            total_files=total_files,
            processed_files=processed_files,
            processing_time_ms=processing_time,
            processed_documents=processed_docs[:5]  # Limit to first 5 documents
        )
        
    except Exception as e:
        logger.error(f"OCR processing failed: {e}")
        return OCRResult(
            success=False,
            message=f"OCR processing failed: {str(e)}",
            total_files=0,
            processed_files=0,
            processing_time_ms=(time.time() - start_time) * 1000,
            error=str(e)
        )

@router.post("/upload", response_model=OCRResult)
async def upload_and_process(
    file: UploadFile = File(...),
    ocr_engine: str = Form("tesseract"),
    ocr_dpi: int = Form(150),
    ocr_languages: str = Form("rus,eng"),
    ocr_confidence: float = Form(0.5),
    enable_layout: bool = Form(False)
):
    """
    Upload and process a single file using OCR.
    
    Args:
        file: Uploaded file
        ocr_engine: OCR engine to use
        ocr_dpi: DPI for image processing
        ocr_languages: OCR languages
        ocr_confidence: Confidence threshold
        enable_layout: Enable layout detection
    
    Returns:
        OCR processing result
    """
    start_time = time.time()
    
    try:
        if not OCR_AVAILABLE:
            return OCRResult(
                success=False,
                message="OCR engine not available",
                total_files=0,
                processed_files=0,
                error="Data ingestion engine not available"
            )
        
        # Save uploaded file
        uploads_dir = Path("uploads")
        if not uploads_dir.exists():
            uploads_dir.mkdir(parents=True)
        
        file_path = uploads_dir / file.filename
        
        # Save file
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(f"✅ File uploaded: {file.filename}")
        
        # Initialize OCR engine
        engine = DataIngestionEngine(
            raw_dir="uploads",
            processed_dir="processed",
            ocr_engine=ocr_engine,
            ocr_dpi=ocr_dpi,
            ocr_languages=ocr_languages.split(","),
            ocr_confidence=ocr_confidence,
            enable_layout=enable_layout
        )
        
        # Process file
        chunks = engine.process_single_file(str(file_path))
        
        processing_time = (time.time() - start_time) * 1000
        
        if chunks:
            file_stat = file_path.stat()
            
            file_info = FileInfo(
                filename=file.filename,
                size=file_stat.st_size,
                content_type=file_path.suffix.lower(),
                pages=len(chunks),
                ocr_engine=ocr_engine,
                processing_time_ms=processing_time
            )
            
            processed_doc = ProcessedDocument(
                filename=file.filename,
                total_chunks=len(chunks),
                ocr_engine=ocr_engine,
                processing_time_ms=processing_time,
                file_info=file_info
            )
            
            logger.info(f"✅ Processed {file.filename}: {len(chunks)} chunks")
            
            return OCRResult(
                success=True,
                message=f"Successfully processed {file.filename}",
                total_files=1,
                processed_files=1,
                processing_time_ms=processing_time,
                processed_documents=[processed_doc]
            )
        else:
            logger.warning(f"⚠️ No chunks extracted from {file.filename}")
            
            return OCRResult(
                success=False,
                message=f"No chunks extracted from {file.filename}",
                total_files=1,
                processed_files=0,
                processing_time_ms=processing_time,
                error="No chunks extracted"
            )
        
    except Exception as e:
        logger.error(f"OCR processing failed: {e}")
        return OCRResult(
            success=False,
            message=f"OCR processing failed: {str(e)}",
            total_files=0,
            processed_files=0,
            processing_time_ms=(time.time() - start_time) * 1000,
            error=str(e)
        )

@router.get("/status")
async def get_ocr_status():
    """Get OCR processing status."""
    try:
        if not OCR_AVAILABLE:
            return {
                "status": "unavailable",
                "message": "OCR engine not available",
                "engines": []
            }
        
        # Check uploads directory
        uploads_dir = Path("uploads")
        if not uploads_dir.exists():
            uploads_dir.mkdir(parents=True)
        
        uploaded_files = list(uploads_dir.glob("*"))
        
        # Check processed directory
        processed_dir = Path("processed")
        processed_files = []
        if processed_dir.exists():
            processed_files = list(processed_dir.glob("*.jsonl"))
        
        return {
            "status": "available",
            "message": "OCR engine ready",
            "engines": ["tesseract", "surya", "doctr"],
            "uploaded_files": len(uploaded_files),
            "processed_files": len(processed_files),
            "uploads_directory": str(uploads_dir),
            "processed_directory": str(processed_dir)
        }
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        return {
            "status": "error",
            "message": f"Status check failed: {str(e)}",
            "error": str(e)
        }

@router.get("/engines")
async def get_ocr_engines():
    """Get available OCR engines."""
    return {
        "engines": [
            {
                "name": "tesseract",
                "description": "Fast, lightweight OCR engine",
                "languages": ["rus", "eng", "deu", "fra", "spa"],
                "supported_formats": [".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"]
            },
            {
                "name": "surya",
                "description": "Modern neural OCR engine",
                "languages": ["rus", "eng", "deu", "fra", "spa", "chi", "jpn"],
                "supported_formats": [".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"]
            },
            {
                "name": "doctr",
                "description": "Document-oriented OCR engine",
                "languages": ["rus", "eng", "deu", "fra", "spa"],
                "supported_formats": [".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"]
            }
        ]
    }

@router.delete("/cleanup")
async def cleanup_files():
    """Clean up uploaded and processed files."""
    try:
        import shutil
        
        uploads_dir = Path("uploads")
        processed_dir = Path("processed")
        
        deleted_files = 0
        
        # Clean uploads
        if uploads_dir.exists():
            for file_path in uploads_dir.glob("*"):
                try:
                    file_path.unlink()
                    deleted_files += 1
                    logger.info(f"Deleted upload: {file_path.name}")
                except Exception as e:
                    logger.warning(f"Failed to delete upload {file_path.name}: {e}")
        
        # Clean processed
        if processed_dir.exists():
            for file_path in processed_dir.glob("*"):
                try:
                    file_path.unlink()
                    deleted_files += 1
                    logger.info(f"Deleted processed: {file_path.name}")
                except Exception as e:
                    logger.warning(f"Failed to delete processed {file_path.name}: {e}")
        
        return {
            "success": True,
            "message": f"Cleaned up {deleted_files} files",
            "deleted_files": deleted_files
        }
        
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        return {
            "success": False,
            "message": f"Cleanup failed: {str(e)}",
            "error": str(e)
        }

@router.get("/health")
async def health_check():
    """OCR health check endpoint."""
    try:
        if not OCR_AVAILABLE:
            return {
                "status": "unhealthy",
                "ocr_available": False,
                "message": "OCR engine not available"
            }
        
        # Test OCR engine
        engine = DataIngestionEngine(
            raw_dir="uploads",
            processed_dir="processed",
            ocr_engine="tesseract",
            ocr_dpi=150,
            ocr_languages=["rus", "eng"],
            ocr_confidence=0.5,
            enable_layout=False
        )
        
        return {
            "status": "healthy",
            "ocr_available": True,
            "message": "OCR engine ready",
            "supported_engines": ["tesseract", "surya", "doctr"],
            "test_result": "OCR engine initialized successfully"
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "ocr_available": False,
            "message": f"Health check failed: {str(e)}"
        }
