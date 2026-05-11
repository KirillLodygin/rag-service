"""
Enhanced OCR API Endpoints with RAG Integration (Final Version)

Advanced OCR endpoints with progress tracking, error handling, and automatic RAG integration.
Uses EnhancedOCRAdapter with caching and performance optimizations.
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
import time
import os
import asyncio
from pathlib import Path
import uuid
import json

# Import our enhanced adapter
from api.ocr_adapter_enhanced import EnhancedOCRAdapter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Progress tracking
class ProcessingProgress(BaseModel):
    """Processing progress information."""
    task_id: str
    filename: str
    status: str = Field(..., description="Processing status: pending, processing, completed, failed")
    progress_percent: float = Field(0.0, ge=0.0, le=100.0)
    current_step: str = Field(..., description="Current processing step")
    total_chunks: Optional[int] = None
    processed_chunks: Optional[int] = None
    error_message: Optional[str] = None
    processing_time_ms: Optional[float] = None
    performance_metrics: Optional[Dict[str, Any]] = None

class OCRRequest(BaseModel):
    """Enhanced OCR processing request."""
    ocr_engine: str = Field("tesseract", description="OCR engine to use")
    ocr_dpi: Optional[int] = Field(150, description="DPI for image processing")
    ocr_languages: Optional[List[str]] = Field(["rus", "eng"], description="OCR languages")
    ocr_confidence: Optional[float] = Field(0.5, description="Confidence threshold")
    enable_layout: bool = Field(False, description="Enable layout detection")
    auto_add_to_rag: bool = Field(True, description="Automatically add processed documents to RAG")
    chunk_size: int = Field(1000, description="Chunk size for text splitting")
    chunk_overlap: int = Field(200, description="Overlap between chunks")

class OCRResult(BaseModel):
    """Enhanced OCR processing result."""
    success: bool
    message: str
    task_id: str
    total_files: int
    processed_files: int
    processing_time_ms: Optional[float] = None
    error: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None

class DocumentMetrics(BaseModel):
    """Document processing metrics."""
    filename: str
    file_size_bytes: int
    processing_time_ms: float
    total_chunks: int
    ocr_confidence_avg: Optional[float] = None
    text_extraction_method: str
    layout_detection_used: bool
    pages_processed: int
    performance_metrics: Optional[Dict[str, Any]] = None

# Global progress tracking
processing_tasks: Dict[str, ProcessingProgress] = {}

# Create router
router = APIRouter(prefix="/ocr", tags=["Enhanced OCR"])

# Initialize enhanced OCR adapter
ocr_adapter = EnhancedOCRAdapter()

async def update_progress(task_id: str, filename: str, status: str, progress: float, step: str, **kwargs):
    """Update processing progress with detailed logging."""
    progress_data = ProcessingProgress(
        task_id=task_id,
        filename=filename,
        status=status,
        progress_percent=progress,
        current_step=step,
        **kwargs
    )
    processing_tasks[task_id] = progress_data
    
    # Structured logging
    log_data = {
        "task_id": task_id,
        "filename": filename,
        "status": status,
        "progress_percent": progress,
        "current_step": step,
        "timestamp": time.time()
    }
    log_data.update(kwargs)
    
    logger.info(f"📊 Progress Update: {json.dumps(log_data, ensure_ascii=False)}")

async def process_document_background(
    task_id: str,
    file_path: str,
    request: OCRRequest,
    background_tasks: BackgroundTasks
):
    """Background task for document processing with enhanced adapter."""
    filename = Path(file_path).name
    start_time = time.time()
    
    try:
        await update_progress(task_id, filename, "processing", 0.0, "Initializing Enhanced OCR engine")
        
        # Process document using enhanced adapter
        logger.info(f"🚀 Starting enhanced processing for {filename}")
        
        result = ocr_adapter.process_document(
            file_path=file_path,
            ocr_engine=request.ocr_engine,
            ocr_dpi=request.ocr_dpi,
            ocr_languages=request.ocr_languages,
            ocr_confidence=request.ocr_confidence,
            enable_layout=request.enable_layout,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        
        if not result["success"]:
            await update_progress(
                task_id, filename, "failed", 100.0, "Processing failed",
                error_message=result["error"],
                processing_time_ms=result["metrics"].get("processing_time_ms", 0)
            )
            return
        
        await update_progress(
            task_id, filename, "processing", 70.0, f"Extracted {result['metrics']['total_chunks']} text chunks"
        )
        
        # Save processed chunks
        output_file = ocr_adapter.save_processed_chunks(result["chunks"], filename)
        
        await update_progress(task_id, filename, "processing", 80.0, "Chunks saved to disk")
        
        # Add to RAG if requested
        if request.auto_add_to_rag:
            await update_progress(task_id, filename, "processing", 85.0, "Adding to RAG index")
            
            try:
                from core.rag_engine_simple import create_simple_rag_engine
                rag_engine = create_simple_rag_engine()
                
                # Add chunks to RAG with performance optimization
                logger.info(f"🔄 Adding {len(result['chunks'])} chunks to RAG...")
                
                batch_size = 100  # Process in batches for better performance
                for i in range(0, len(result["chunks"]), batch_size):
                    batch = result["chunks"][i:i + batch_size]
                    
                    for chunk in batch:
                        rag_engine.documents.append({
                            'content': chunk['content'],
                            'metadata': chunk['metadata']
                        })
                    
                    if i + batch_size < len(result["chunks"]):
                        await update_progress(
                            task_id, filename, "processing", 85.0 + (i / len(result["chunks"])) * 10.0,
                            f"Adding to RAG: {i + batch_size}/{len(result['chunks'])} chunks"
                        )
                
                # Rebuild index
                logger.info("🔄 Rebuilding RAG index...")
                rag_engine.build_index(force_rebuild=True)
                
                await update_progress(task_id, filename, "processing", 95.0, "Added to RAG index")
                logger.info("✅ Successfully added to RAG index")
                
            except Exception as e:
                logger.error(f"❌ Failed to add to RAG: {e}")
                await update_progress(
                    task_id, filename, "processing", 95.0, "RAG integration failed",
                    error_message=f"RAG integration error: {str(e)}"
                )
        
        # Calculate performance metrics
        processing_time = (time.time() - start_time) * 1000
        file_size = Path(file_path).stat().st_size
        
        performance_metrics = {
            "chunks_per_second": len(result["chunks"]) / (processing_time / 1000) if processing_time > 0 else 0,
            "bytes_per_second": file_size / (processing_time / 1000) if processing_time > 0 else 0,
            "avg_chunk_size": sum(len(chunk["content"]) for chunk in result["chunks"]) / len(result["chunks"]) if result["chunks"] else 0,
            "cached": result["metrics"].get("cached", False)
        }
        
        await update_progress(
            task_id, filename, "completed", 100.0, "Processing completed",
            total_chunks=result["metrics"]["total_chunks"],
            processed_chunks=result["metrics"]["total_chunks"],
            processing_time_ms=processing_time,
            performance_metrics=performance_metrics
        )
        
        logger.info(f"✅ Successfully completed processing {filename}")
        logger.info(f"📊 Performance: {json.dumps(performance_metrics, ensure_ascii=False)}")
        
    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        logger.error(f"❌ Error processing {filename}: {e}")
        await update_progress(
            task_id, filename, "failed", 100.0, "Processing failed",
            error_message=str(e),
            processing_time_ms=processing_time
        )

@router.post("/upload-enhanced", response_model=OCRResult)
async def upload_and_process_enhanced(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    ocr_engine: str = Form("tesseract"),
    ocr_dpi: int = Form(150),
    ocr_languages: str = Form("rus,eng"),
    ocr_confidence: float = Form(0.5),
    enable_layout: bool = Form(False),
    auto_add_to_rag: bool = Form(True),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200)
):
    """
    Upload and process a document with enhanced features and optimization.
    
    Args:
        file: Uploaded file
        ocr_engine: OCR engine to use
        ocr_dpi: DPI for image processing
        ocr_languages: OCR languages (comma-separated)
        ocr_confidence: Confidence threshold
        enable_layout: Enable layout detection
        auto_add_to_rag: Automatically add to RAG index
        chunk_size: Chunk size for text splitting
        chunk_overlap: Overlap between chunks
    
    Returns:
        OCR processing result with task ID for progress tracking
    """
    start_time = time.time()
    
    try:
        # Generate task ID
        task_id = str(uuid.uuid4())
        
        logger.info(f"📤 Enhanced file upload request: {file.filename}")
        logger.info(f"   Engine: {ocr_engine}")
        logger.info(f"   DPI: {ocr_dpi}")
        logger.info(f"   Languages: {ocr_languages}")
        logger.info(f"   Confidence: {ocr_confidence}")
        logger.info(f"   Layout: {enable_layout}")
        logger.info(f"   Auto RAG: {auto_add_to_rag}")
        logger.info(f"   Chunk size: {chunk_size}")
        logger.info(f"   Chunk overlap: {chunk_overlap}")
        
        # Save uploaded file
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        file_path = uploads_dir / file.filename
        
        # Save file with error handling
        try:
            content = await file.read()
            with open(file_path, "wb") as buffer:
                buffer.write(content)
            logger.info(f"✅ File saved: {file.filename} ({len(content)} bytes)")
        except Exception as e:
            logger.error(f"❌ Failed to save file {file.filename}: {e}")
            return OCRResult(
                success=False,
                message=f"Failed to save file: {str(e)}",
                task_id="",
                total_files=0,
                processed_files=0,
                processing_time_ms=(time.time() - start_time) * 1000,
                error=str(e)
            )
        
        # Create request object
        request = OCRRequest(
            ocr_engine=ocr_engine,
            ocr_dpi=ocr_dpi,
            ocr_languages=ocr_languages.split(","),
            ocr_confidence=ocr_confidence,
            enable_layout=enable_layout,
            auto_add_to_rag=auto_add_to_rag,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Start background processing
        background_tasks.add_task(
            process_document_background,
            task_id,
            str(file_path),
            request,
            background_tasks
        )
        
        # Initialize progress
        await update_progress(task_id, file.filename, "pending", 0.0, "Queued for enhanced processing")
        
        logger.info(f"🎯 Enhanced task created: {task_id}")
        
        return OCRResult(
            success=True,
            message=f"File {file.filename} queued for enhanced processing",
            task_id=task_id,
            total_files=1,
            processed_files=0,
            processing_time_ms=(time.time() - start_time) * 1000
        )
        
    except Exception as e:
        logger.error(f"❌ Enhanced OCR processing failed: {e}")
        return OCRResult(
            success=False,
            message=f"Enhanced OCR processing failed: {str(e)}",
            task_id="",
            total_files=0,
            processed_files=0,
            processing_time_ms=(time.time() - start_time) * 1000,
            error=str(e)
        )

@router.get("/progress/{task_id}", response_model=ProcessingProgress)
async def get_processing_progress(task_id: str):
    """
    Get processing progress for a task with detailed information.
    
    Args:
        task_id: Task ID returned from upload-enhanced endpoint
    
    Returns:
        Current processing progress with performance metrics
    """
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    progress = processing_tasks[task_id]
    logger.info(f"📈 Enhanced progress requested for task {task_id}: {progress.status} ({progress.progress_percent}%)")
    return progress

@router.get("/tasks", response_model=List[ProcessingProgress])
async def list_processing_tasks():
    """
    List all processing tasks with performance metrics.
    
    Returns:
        List of all processing tasks
    """
    tasks = list(processing_tasks.values())
    logger.info(f"📋 Enhanced tasks list requested: {len(tasks)} tasks")
    return tasks

@router.delete("/tasks/{task_id}")
async def delete_task(task_id: str):
    """
    Delete a processing task.
    
    Args:
        task_id: Task ID to delete
    
    Returns:
        Success message
    """
    if task_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    del processing_tasks[task_id]
    logger.info(f"🗑️ Enhanced task deleted: {task_id}")
    return {"message": "Task deleted successfully"}

@router.get("/metrics", response_model=List[DocumentMetrics])
async def get_processing_metrics():
    """
    Get metrics for processed documents with performance data.
    
    Returns:
        List of document processing metrics with performance information
    """
    metrics = []
    
    # Scan processed directory for metrics files
    processed_dir = Path("processed")
    if processed_dir.exists():
        for file_path in processed_dir.glob("*_processed.jsonl"):
            try:
                # Calculate metrics from processed files
                file_stat = file_path.stat()
                
                # Read first few lines to estimate
                chunk_count = 0
                total_content_length = 0
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        if i >= 100:  # Limit reading for performance
                            break
                        try:
                            chunk = json.loads(line)
                            chunk_count += 1
                            total_content_length += len(chunk.get('content', ''))
                        except json.JSONDecodeError:
                            continue
                
                if chunk_count > 0:
                    avg_chunk_size = total_content_length / chunk_count
                    
                    metric = DocumentMetrics(
                        filename=file_path.name,
                        file_size_bytes=file_stat.st_size,
                        processing_time_ms=0,  # Would need actual processing time
                        total_chunks=chunk_count,
                        text_extraction_method="enhanced_ocr",
                        layout_detection_used=False,
                        pages_processed=0,
                        performance_metrics={
                            "avg_chunk_size": avg_chunk_size,
                            "estimated_total_chunks": chunk_count * (file_stat.st_size / (100 * 1024)) if file_stat.st_size > 0 else 0
                        }
                    )
                    metrics.append(metric)
                    
            except Exception as e:
                logger.error(f"Error loading metrics from {file_path}: {e}")
    
    logger.info(f"📊 Enhanced metrics requested: {len(metrics)} documents")
    return metrics

@router.get("/engines")
async def get_ocr_engines():
    """
    Get information about available OCR engines with enhanced adapter info.
    
    Returns:
        Enhanced OCR engines information
    """
    engine_info = ocr_adapter.get_engine_info()
    logger.info("🔧 Enhanced OCR engines info requested")
    return engine_info

@router.post("/batch-process", response_model=OCRResult)
async def batch_process_documents(
    background_tasks: BackgroundTasks,
    request: OCRRequest
):
    """
    Process all documents in uploads directory with optimization.
    
    Args:
        request: OCR processing configuration
    
    Returns:
        Batch processing result
    """
    start_time = time.time()
    
    try:
        logger.info("🚀 Starting enhanced batch processing")
        
        # Get uploaded files
        uploads_dir = Path("uploads")
        if not uploads_dir.exists():
            return OCRResult(
                success=False,
                message="No uploads directory found",
                task_id="",
                total_files=0,
                processed_files=0,
                error="No uploads directory"
            )
        
        uploaded_files = list(uploads_dir.glob("*"))
        total_files = len(uploaded_files)
        
        if total_files == 0:
            return OCRResult(
                success=False,
                message="No files found in uploads directory",
                task_id="",
                total_files=0,
                processed_files=0,
                error="No files to process"
            )
        
        logger.info(f"📁 Found {total_files} files for enhanced batch processing")
        
        # Process each file
        task_ids = []
        for i, file_path in enumerate(uploaded_files):
            task_id = str(uuid.uuid4())
            task_ids.append(task_id)
            
            # Start background processing
            background_tasks.add_task(
                process_document_background,
                task_id,
                str(file_path),
                request,
                background_tasks
            )
            
            # Initialize progress
            await update_progress(
                task_id, file_path.name, "pending", 0.0, 
                f"Queued for enhanced batch processing ({i+1}/{total_files})"
            )
        
        logger.info(f"🎯 Enhanced batch processing started: {total_files} tasks created")
        
        return OCRResult(
            success=True,
            message=f"Enhanced batch processing started for {total_files} files",
            task_id=",".join(task_ids),  # Comma-separated task IDs
            total_files=total_files,
            processed_files=0,
            processing_time_ms=(time.time() - start_time) * 1000
        )
        
    except Exception as e:
        logger.error(f"❌ Enhanced batch processing failed: {e}")
        return OCRResult(
            success=False,
            message=f"Enhanced batch processing failed: {str(e)}",
            task_id="",
            total_files=0,
            processed_files=0,
            processing_time_ms=(time.time() - start_time) * 1000,
            error=str(e)
        )

@router.get("/performance-stats")
async def get_performance_stats():
    """
    Get overall performance statistics.
    
    Returns:
        Performance statistics
    """
    stats = {
        "total_tasks": len(processing_tasks),
        "completed_tasks": len([t for t in processing_tasks.values() if t.status == "completed"]),
        "failed_tasks": len([t for t in processing_tasks.values() if t.status == "failed"]),
        "average_processing_time": 0,
        "total_chunks_processed": 0
    }
    
    # Calculate averages
    completed_tasks = [t for t in processing_tasks.values() if t.status == "completed"]
    if completed_tasks:
        processing_times = [t.processing_time_ms for t in completed_tasks if t.processing_time_ms]
        stats["average_processing_time"] = sum(processing_times) / len(processing_times)
        stats["total_chunks_processed"] = sum([t.total_chunks or 0 for t in completed_tasks])
    
    logger.info(f"📊 Enhanced performance stats: {json.dumps(stats, ensure_ascii=False)}")
    return stats

@router.get("/cache-stats")
async def get_cache_stats():
    """
    Get cache statistics.
    
    Returns:
        Cache statistics
    """
    cache_stats = ocr_adapter.get_cache_stats()
    logger.info(f"📊 Cache stats requested: {json.dumps(cache_stats, ensure_ascii=False)}")
    return cache_stats

@router.post("/clear-cache")
async def clear_cache():
    """
    Clear embedding cache.
    
    Returns:
        Success message
    """
    ocr_adapter.clear_cache()
    return {"message": "Cache cleared successfully"}
