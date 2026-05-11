"""
OCR Adapter for DataIngestionEngine

Adapter to bridge enhanced OCR parameters with DataIngestionEngine limitations.
"""

import logging
from typing import Optional, List
from pathlib import Path
import time
import json

logger = logging.getLogger(__name__)

class OCRAdapter:
    """Adapter for OCR processing with enhanced features."""
    
    def __init__(self, raw_dir: str = "uploads", processed_dir: str = "processed"):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.raw_dir.mkdir(exist_ok=True)
        self.processed_dir.mkdir(exist_ok=True)
        
        # Import DataIngestionEngine
        try:
            from core.data_ingestion import DataIngestionEngine
            self.DataIngestionEngine = DataIngestionEngine
            self.engine_available = True
            logger.info("✅ DataIngestionEngine imported successfully")
        except ImportError as e:
            logger.error(f"❌ Failed to import DataIngestionEngine: {e}")
            self.engine_available = False
            self.DataIngestionEngine = None
    
    def process_document(
        self,
        file_path: str,
        ocr_engine: str = "tesseract",
        ocr_dpi: Optional[int] = None,
        ocr_languages: Optional[List[str]] = None,
        ocr_confidence: Optional[float] = None,
        enable_layout: bool = False,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> dict:
        """
        Process document with enhanced parameters.
        
        Returns:
            Dict with processing results and metadata
        """
        if not self.engine_available:
            return {
                "success": False,
                "error": "DataIngestionEngine not available",
                "chunks": [],
                "metrics": {}
            }
        
        start_time = time.time()
        filename = Path(file_path).name
        
        try:
            logger.info(f"🚀 Starting OCR processing: {filename}")
            logger.info(f"   Engine: {ocr_engine}")
            logger.info(f"   DPI: {ocr_dpi}")
            logger.info(f"   Languages: {ocr_languages}")
            logger.info(f"   Confidence: {ocr_confidence}")
            logger.info(f"   Layout: {enable_layout}")
            logger.info(f"   Chunk size: {chunk_size}")
            logger.info(f"   Chunk overlap: {chunk_overlap}")
            
            # Initialize DataIngestionEngine with supported parameters only
            engine = self.DataIngestionEngine(
                raw_dir=str(self.raw_dir),
                processed_dir=str(self.processed_dir),
                ocr_engine=ocr_engine,
                enable_layout=enable_layout
            )
            
            logger.info("✅ DataIngestionEngine initialized")
            
            # Process file
            logger.info("📄 Processing document...")
            # Use run method instead of process_single_file
            engine.run()
            
            # Load processed chunks from the output file
            chunks_file = self.processed_dir / f"{Path(file_path).stem}_processed.jsonl"
            chunks = []
            
            if chunks_file.exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            chunk = json.loads(line.strip())
                            chunks.append(chunk)
                        except json.JSONDecodeError:
                            continue
            
            # Load processed chunks from the output file
            chunks_file = self.processed_dir / f"{Path(file_path).stem}_processed.jsonl"
            chunks = []
            
            if chunks_file.exists():
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            chunk = json.loads(line.strip())
                            chunks.append(chunk)
                        except json.JSONDecodeError:
                            continue
            
            processing_time = (time.time() - start_time) * 1000
            
            if not chunks:
                logger.warning(f"⚠️ No chunks extracted from {filename}")
                return {
                    "success": False,
                    "error": "No chunks extracted from document",
                    "chunks": [],
                    "metrics": {
                        "filename": filename,
                        "file_size_bytes": Path(file_path).stat().st_size,
                        "processing_time_ms": processing_time,
                        "total_chunks": 0,
                        "ocr_engine": ocr_engine,
                        "layout_detection_used": enable_layout
                    }
                }
            
            logger.info(f"✅ Successfully extracted {len(chunks)} chunks from {filename}")
            
            # Enhance chunks with additional metadata
            enhanced_chunks = []
            for i, chunk in enumerate(chunks):
                enhanced_chunk = {
                    'content': chunk.get('content', ''),
                    'metadata': {
                        **chunk.get('metadata', {}),
                        'chunk_index': i,
                        'ocr_engine': ocr_engine,
                        'ocr_dpi': ocr_dpi,
                        'ocr_languages': ocr_languages,
                        'ocr_confidence': ocr_confidence,
                        'chunk_size': chunk_size,
                        'chunk_overlap': chunk_overlap,
                        'processing_timestamp': time.time()
                    }
                }
                enhanced_chunks.append(enhanced_chunk)
            
            # Calculate metrics
            file_stat = Path(file_path).stat()
            pages_processed = len(set(chunk.get('metadata', {}).get('page', 0) for chunk in chunks))
            
            metrics = {
                "filename": filename,
                "file_size_bytes": file_stat.st_size,
                "processing_time_ms": processing_time,
                "total_chunks": len(chunks),
                "ocr_engine": ocr_engine,
                "ocr_dpi": ocr_dpi,
                "ocr_languages": ocr_languages,
                "ocr_confidence": ocr_confidence,
                "layout_detection_used": enable_layout,
                "pages_processed": pages_processed,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap
            }
            
            logger.info(f"📊 Processing metrics:")
            logger.info(f"   Processing time: {processing_time:.2f}ms")
            logger.info(f"   Total chunks: {len(chunks)}")
            logger.info(f"   Pages processed: {pages_processed}")
            logger.info(f"   File size: {file_stat.st_size} bytes")
            
            return {
                "success": True,
                "chunks": enhanced_chunks,
                "metrics": metrics,
                "error": None
            }
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            logger.error(f"❌ Error processing {filename}: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "chunks": [],
                "metrics": {
                    "filename": filename,
                    "file_size_bytes": Path(file_path).stat().st_size,
                    "processing_time_ms": processing_time,
                    "total_chunks": 0,
                    "ocr_engine": ocr_engine,
                    "layout_detection_used": enable_layout
                }
            }
    
    def save_processed_chunks(self, chunks: List[dict], filename: str) -> str:
        """Save processed chunks to JSONL file."""
        output_file = self.processed_dir / f"{Path(filename).stem}_processed.jsonl"
        
        logger.info(f"💾 Saving {len(chunks)} chunks to {output_file}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        
        logger.info(f"✅ Chunks saved successfully")
        return str(output_file)
    
    def get_engine_info(self) -> dict:
        """Get information about available OCR engines."""
        if not self.engine_available:
            return {"available": False, "engines": []}
        
        # Return supported engines based on DataIngestionEngine
        engines = [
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
        
        return {
            "available": True,
            "engines": engines,
            "adapter_version": "1.0.0"
        }
