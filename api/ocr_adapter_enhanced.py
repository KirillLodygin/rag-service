"""
Enhanced OCR Adapter with Embedding Caching

Advanced OCR adapter using EnhancedDataIngestionEngine with performance optimizations.
"""

import logging
from typing import Optional, List, Dict, Any
from pathlib import Path
import time
import json
import hashlib
import pickle
from functools import lru_cache

logger = logging.getLogger(__name__)

class EnhancedOCRAdapter:
    """Enhanced OCR adapter with caching and performance optimizations."""
    
    def __init__(self, raw_dir: str = "uploads", processed_dir: str = "processed"):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.raw_dir.mkdir(exist_ok=True)
        self.processed_dir.mkdir(exist_ok=True)
        
        # Import Enhanced Data Ingestion Engine
        try:
            from core.data_ingestion_enhanced import EnhancedDataIngestionEngine
            self.DataIngestionEngine = EnhancedDataIngestionEngine
            self.engine_available = True
            logger.info("✅ EnhancedDataIngestionEngine imported successfully")
        except ImportError as e:
            logger.error(f"❌ Failed to import EnhancedDataIngestionEngine: {e}")
            # Fallback to original
            try:
                from core.data_ingestion import DataIngestionEngine
                self.DataIngestionEngine = DataIngestionEngine
                self.engine_available = True
                logger.info("✅ Fallback to DataIngestionEngine")
            except ImportError as e2:
                logger.error(f"❌ Failed to import DataIngestionEngine: {e2}")
                self.engine_available = False
                self.DataIngestionEngine = None
        
        # Embedding cache
        self.embedding_cache = {}
        self.cache_dir = Path("cache/embeddings")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"✅ Enhanced OCR Adapter initialized")
        logger.info(f"  Raw dir: {self.raw_dir}")
        logger.info(f"  Processed dir: {self.processed_dir}")
        logger.info(f"  Cache dir: {self.cache_dir}")
    
    def _get_file_hash(self, file_path: str) -> str:
        """Get hash of file for caching."""
        try:
            with open(file_path, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            return file_hash
        except Exception as e:
            logger.error(f"Failed to hash file {file_path}: {e}")
            return str(time.time())  # Fallback to timestamp
    
    def _cache_embeddings(self, chunks: List[dict], file_hash: str):
        """Cache embeddings for processed chunks."""
        try:
            cache_file = self.cache_dir / f"{file_hash}.pkl"
            with open(cache_file, 'wb') as f:
                pickle.dump(chunks, f)
            logger.info(f"✅ Cached {len(chunks)} chunks for {file_hash}")
        except Exception as e:
            logger.error(f"Failed to cache embeddings: {e}")
    
    def _load_cached_embeddings(self, file_hash: str) -> Optional[List[dict]]:
        """Load cached embeddings if available."""
        try:
            cache_file = self.cache_dir / f"{file_hash}.pkl"
            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    chunks = pickle.load(f)
                logger.info(f"✅ Loaded {len(chunks)} cached chunks for {file_hash}")
                return chunks
        except Exception as e:
            logger.error(f"Failed to load cached embeddings: {e}")
        return None
    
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
        Process document with enhanced features and caching.
        
        Returns:
            Dict with processing results and metadata
        """
        if not self.engine_available:
            return {
                "success": False,
                "error": "Data ingestion engine not available",
                "chunks": [],
                "metrics": {}
            }
        
        start_time = time.time()
        filename = Path(file_path).name
        file_hash = self._get_file_hash(file_path)
        
        try:
            logger.info(f"🚀 Starting Enhanced OCR processing: {filename}")
            logger.info(f"   Engine: {ocr_engine}")
            logger.info(f"   DPI: {ocr_dpi}")
            logger.info(f"   Languages: {ocr_languages}")
            logger.info(f"   Confidence: {ocr_confidence}")
            logger.info(f"   Layout: {enable_layout}")
            logger.info(f"   Chunk size: {chunk_size}")
            logger.info(f"   Chunk overlap: {chunk_overlap}")
            logger.info(f"   File hash: {file_hash}")
            
            # Check cache first
            cached_chunks = self._load_cached_embeddings(file_hash)
            if cached_chunks:
                processing_time = (time.time() - start_time) * 1000
                
                metrics = {
                    "filename": filename,
                    "file_size_bytes": Path(file_path).stat().st_size,
                    "processing_time_ms": processing_time,
                    "total_chunks": len(cached_chunks),
                    "ocr_engine": ocr_engine,
                    "layout_detection_used": enable_layout,
                    "cached": True,
                    "pages_processed": len(set(chunk.get('metadata', {}).get('page', 0) for chunk in cached_chunks))
                }
                
                logger.info(f"✅ Used cached results for {filename}")
                return {
                    "success": True,
                    "chunks": cached_chunks,
                    "metrics": metrics,
                    "error": None
                }
            
            # Initialize Enhanced DataIngestionEngine
            engine = self.DataIngestionEngine(
                raw_dir=self.raw_dir,
                processed_dir=self.processed_dir,
                ocr_engine=ocr_engine,
                enable_layout=enable_layout
            )
            
            logger.info("✅ Enhanced DataIngestionEngine initialized")
            
            # Process file using enhanced method
            logger.info("📄 Processing document with enhanced engine...")
            chunks = engine.process_single_file(file_path)
            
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
                        "layout_detection_used": enable_layout,
                        "cached": False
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
                        'processing_timestamp': time.time(),
                        'file_hash': file_hash
                    }
                }
                enhanced_chunks.append(enhanced_chunk)
            
            # Cache the results
            self._cache_embeddings(enhanced_chunks, file_hash)
            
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
                "chunk_overlap": chunk_overlap,
                "cached": False,
                "file_hash": file_hash
            }
            
            logger.info(f"📊 Enhanced processing metrics:")
            logger.info(f"   Processing time: {processing_time:.2f}ms")
            logger.info(f"   Total chunks: {len(chunks)}")
            logger.info(f"   Pages processed: {pages_processed}")
            logger.info(f"   File size: {file_stat.st_size} bytes")
            logger.info(f"   Cached: False (new processing)")
            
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
                    "layout_detection_used": enable_layout,
                    "cached": False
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
        
        # Return supported engines based on EnhancedDataIngestionEngine
        engines = [
            {
                "name": "tesseract",
                "description": "Fast, lightweight OCR engine",
                "languages": ["rus", "eng", "deu", "fra", "spa"],
                "supported_formats": [".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"],
                "performance": "fast"
            },
            {
                "name": "surya",
                "description": "Modern neural OCR engine",
                "languages": ["rus", "eng", "deu", "fra", "spa", "chi", "jpn"],
                "supported_formats": [".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"],
                "performance": "accurate"
            },
            {
                "name": "doctr",
                "description": "Document-oriented OCR engine",
                "languages": ["rus", "eng", "deu", "fra", "spa"],
                "supported_formats": [".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".bmp"],
                "performance": "structured"
            }
        ]
        
        return {
            "available": True,
            "engines": engines,
            "adapter_version": "2.0.0",
            "caching_enabled": True,
            "cache_dir": str(self.cache_dir),
            "enhanced_engine": hasattr(self, 'DataIngestionEngine') and 'Enhanced' in str(self.DataIngestionEngine)
        }
    
    def clear_cache(self):
        """Clear embedding cache."""
        try:
            import shutil
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                logger.info("✅ Cache cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")
    
    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        try:
            cache_files = list(self.cache_dir.glob("*.pkl"))
            total_size = sum(f.stat().st_size for f in cache_files)
            
            return {
                "cached_files": len(cache_files),
                "total_size_bytes": total_size,
                "total_size_mb": total_size / (1024 * 1024),
                "cache_dir": str(self.cache_dir)
            }
        except Exception as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {"cached_files": 0, "total_size_bytes": 0, "total_size_mb": 0}
