"""
Enhanced Data Ingestion Module

Extended version of DataIngestionEngine with additional methods for OCR processing.
"""

from __future__ import annotations

import json
import re
import subprocess
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
import hashlib

import fitz as pymupdf
from docx import Document
import pandas as pd
from pydantic import BaseModel, Field
from loguru import logger

# Optional dependencies with graceful fallback
try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("Pillow or pytesseract not installed. Image OCR will be disabled.")

# Layout detection dependencies (may fail if not installed)
try:
    import cv2
    from doclayout_yolo import YOLOv10
    from huggingface_hub import hf_hub_download
    LAYOUT_AVAILABLE = True
except ImportError as e:
    LAYOUT_AVAILABLE = False
    logger.warning(f"Layout detection libraries not available: {e}. Layout detection will be disabled.")

class EnhancedDataIngestionEngine:
    """Enhanced Data Ingestion Engine with additional methods."""
    
    def __init__(
        self,
        raw_dir: Path = Path("project_data_std/raw"),
        processed_dir: Path = Path("project_data_std/processed"),
        use_unstructured: bool = False,
        enable_layout: bool = False,
        ocr_engine: str = "tesseract",
        layout_model_path: Optional[Path] = None
    ):
        """Initialize Enhanced Data Ingestion Engine."""
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.use_unstructured = use_unstructured
        self.enable_layout = enable_layout
        self.ocr_engine = ocr_engine
        self.layout_model_path = layout_model_path
        
        # Create directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.layout_detector = None
        self._initialize_layout_detector()
        
        logger.info(f"Enhanced DataIngestion Engine initialized")
        logger.info(f"  Raw dir: {raw_dir}")
        logger.info(f"  Processed dir: {processed_dir}")
        logger.info(f"  OCR engine: {ocr_engine}")
        logger.info(f"  Layout detection: {enable_layout}")
    
    def _initialize_layout_detector(self):
        """Initialize layout detector if available."""
        if self.enable_layout and LAYOUT_AVAILABLE:
            try:
                if self.layout_model_path and self.layout_model_path.exists():
                    model_path = str(self.layout_model_path)
                else:
                    # Download default model from Hugging Face
                    logger.info("Downloading default DocLayout-YOLO model... (This may take a moment on first run)")
                    model_path = hf_hub_download(
                        repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                        filename="doclayout_yolo_docstructbench_imgsz1024.pt"
                    )
                self.layout_detector = YOLOv10(model_path)
                self.initialized = True
                logger.info("Layout detector initialized with default model.")
            except Exception as e:
                logger.error(f"Failed to initialize layout detector: {e}")
                self.layout_detector = None
                self.initialized = False
        else:
            self.layout_detector = None
            self.initialized = False
    
    def process_single_file(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Process a single file and return chunks.
        
        Args:
            file_path: Path to the file to process
            
        Returns:
            List of document chunks
        """
        file_path = Path(file_path)
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return []
        
        logger.info(f"Processing file: {file_path}")
        
        # Determine file type and process accordingly
        suffix = file_path.suffix.lower()
        
        if suffix == '.pdf':
            return self._process_pdf(file_path)
        elif suffix in ['.docx', '.doc']:
            return self._process_docx(file_path)
        elif suffix in ['.txt', '.md']:
            return self._process_text(file_path)
        elif suffix in ['.xlsx', '.xls']:
            return self._process_excel(file_path)
        elif suffix in ['.jpg', '.jpeg', '.png', '.tiff', '.bmp']:
            return self._process_image(file_path)
        else:
            logger.warning(f"Unsupported file type: {suffix}")
            return []
    
    def _process_pdf(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process PDF file."""
        logger.info(f"Processing PDF: {file_path}")
        
        try:
            doc = pymupdf.open(file_path)
            chunks = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract text
                text = page.get_text()
                if text.strip():
                    chunk = {
                        'content': text,
                        'metadata': {
                            'source_file': file_path.name,
                            'page': page_num + 1,
                            'chunk_type': 'text',
                            'file_type': 'pdf',
                            'extraction_method': 'pymupdf'
                        }
                    }
                    chunks.append(chunk)
                
                # Extract images for OCR
                if OCR_AVAILABLE:
                    images = page.get_images()
                    for img_index, img in enumerate(images):
                        # Save image temporarily
                        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as temp_file:
                            img.save(temp_file.name)
                            
                            # OCR: image
                            try:
                                ocr_text = pytesseract.image_to_string(
                                    Image.open(temp_file.name),
                                    lang='rus+eng'
                                )
                                if ocr_text.strip():
                                    chunk = {
                                        'content': ocr_text,
                                        'metadata': {
                                            'source_file': file_path.name,
                                            'page': page_num + 1,
                                            'image_index': img_index,
                                            'chunk_type': 'ocr_text',
                                            'file_type': 'pdf',
                                            'extraction_method': f'{self.ocr_engine}_ocr'
                                        }
                                    }
                                    chunks.append(chunk)
                            except Exception as e:
                                logger.error(f"OCR failed for image {img_index}: {e}")
                            finally:
                                # Clean up temp file
                                if Path(temp_file.name).exists():
                                    Path(temp_file.name).unlink()
            
            doc.close()
            logger.info(f"Extracted {len(chunks)} chunks from PDF")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to process PDF {file_path}: {e}")
            return []
    
    def _process_docx(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process DOCX file."""
        logger.info(f"Processing DOCX: {file_path}")
        
        try:
            doc = Document(file_path)
            chunks = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    chunk = {
                        'content': paragraph.text,
                        'metadata': {
                            'source_file': file_path.name,
                            'chunk_type': 'text',
                            'file_type': 'docx',
                            'extraction_method': 'python-docx'
                        }
                    }
                    chunks.append(chunk)
            
            logger.info(f"Extracted {len(chunks)} chunks from DOCX")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to process DOCX {file_path}: {e}")
            return []
    
    def _process_text(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process text file."""
        logger.info(f"Processing text file: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split into chunks
            chunk_size = 1000
            chunk_overlap = 200
            
            chunks = []
            for i in range(0, len(content), chunk_size - chunk_overlap):
                chunk_text = content[i:i + chunk_size]
                if chunk_text.strip():
                    chunk = {
                        'content': chunk_text,
                        'metadata': {
                            'source_file': file_path.name,
                            'chunk_index': i // (chunk_size - chunk_overlap),
                            'chunk_type': 'text',
                            'file_type': 'txt',
                            'extraction_method': 'direct'
                        }
                    }
                    chunks.append(chunk)
            
            logger.info(f"Extracted {len(chunks)} chunks from text file")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to process text file {file_path}: {e}")
            return []
    
    def _process_excel(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process Excel file."""
        logger.info(f"Processing Excel: {file_path}")
        
        try:
            df = pd.read_excel(file_path)
            chunks = []
            
            # Convert each row to text
            for idx, row in df.iterrows():
                row_text = ' '.join([str(val) for val in row if pd.notna(val)])
                if row_text.strip():
                    chunk = {
                        'content': row_text,
                        'metadata': {
                            'source_file': file_path.name,
                            'row': idx + 1,
                            'chunk_type': 'text',
                            'file_type': 'xlsx',
                            'extraction_method': 'pandas'
                        }
                    }
                    chunks.append(chunk)
            
            logger.info(f"Extracted {len(chunks)} chunks from Excel")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to process Excel {file_path}: {e}")
            return []
    
    def _process_image(self, file_path: Path) -> List[Dict[str, Any]]:
        """Process image file."""
        logger.info(f"Processing image: {file_path}")
        
        if not OCR_AVAILABLE:
            logger.warning("OCR not available for image processing")
            return []
        
        try:
            # OCR: image
            text = pytesseract.image_to_string(
                Image.open(file_path),
                lang='rus+eng'
            )
            
            if text.strip():
                chunk = {
                    'content': text,
                    'metadata': {
                        'source_file': file_path.name,
                        'chunk_type': 'ocr_text',
                        'file_type': 'image',
                        'extraction_method': f'{self.ocr_engine}_ocr'
                    }
                }
                logger.info(f"Extracted text from image using {self.ocr_engine}")
                return [chunk]
            else:
                logger.warning("No text extracted from image")
                return []
            
        except Exception as e:
            logger.error(f"Failed to process image {file_path}: {e}")
            return []
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats."""
        return ['.pdf', '.docx', '.doc', '.txt', '.md', '.xlsx', '.xls', 
                '.jpg', '.jpeg', '.png', '.tiff', '.bmp']
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get information about the engine."""
        return {
            'name': 'Enhanced Data Ingestion Engine',
            'version': '1.0.0',
            'ocr_available': OCR_AVAILABLE,
            'layout_available': LAYOUT_AVAILABLE,
            'supported_formats': self.get_supported_formats(),
            'ocr_engine': self.ocr_engine,
            'layout_enabled': self.enable_layout
        }
