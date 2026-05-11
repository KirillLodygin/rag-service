"""
Data Ingestion Module

Loads, parses, chunks, and enriches documents from project_data_std/raw/.
Supports PDF, DOCX, TXT, RTF, XLSX, and images (OCR). Outputs structured JSONL chunks.

New features (based on Fedor's recommendations):
- Document type classification for PDF (text-based vs scanned)
- Layout detection using YOLO‑DoCLayout (real implementation)
- Post-processing cleaning for OCR results
- Formula replacement
- Optional integration with `unstructured` for text documents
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

# Optional unstructured
UNSTRUCTURED_AVAILABLE = False
try:
    from unstructured.partition.auto import partition
    UNSTRUCTURED_AVAILABLE = True
except ImportError:
    logger.debug("Unstructured not installed; will use default extractors.")


class ChunkMetadata(BaseModel):
    source_file: str
    page: Optional[int] = None
    block_type: str = "paragraph"
    chunk_index: int = 0
    char_count: int = 0
    validity_date: Optional[str] = None
    glossary_terms: List[str] = Field(default_factory=list)
    bbox: Optional[Dict[str, float]] = None   # x0, y0, x1, y1 (normalized)
    layout_class: Optional[str] = None        # text, table, figure, header, etc.


class Chunk(BaseModel):
    chunk_id: str
    content: str
    metadata: ChunkMetadata


# ----------------------------------------------------------------------------
# Layout Detector (real implementation using DocLayout-YOLO)
# ----------------------------------------------------------------------------

class LayoutDetector:
    """Detects layout regions on a page image using DocLayout-YOLO."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model = None
        self.initialized = False

        if not LAYOUT_AVAILABLE:
            logger.warning("Layout detection libraries missing. Will treat whole page as one region.")
            return

        # Try to load model from local path if provided
        if model_path and model_path.exists():
            try:
                self.model = YOLOv10(str(model_path))
                self.initialized = True
                logger.info(f"Layout detector initialized with local model from {model_path}")
                return
            except Exception as e:
                logger.error(f"Failed to load local model from {model_path}: {e}")

        # Otherwise download default model from Hugging Face
        try:
            logger.info("Downloading default DocLayout-YOLO model... (This may take a moment on first run)")
            default_model_path = hf_hub_download(
                repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
                filename="doclayout_yolo_docstructbench_imgsz1024.pt"
            )
            self.model = YOLOv10(default_model_path)
            self.initialized = True
            logger.info("Layout detector initialized with default model.")
        except Exception as e:
            logger.error(f"Failed to initialize layout detector: {e}")

    def detect(self, image_path: Path) -> List[Dict[str, Any]]:
        """
        Returns a list of regions: each dict contains 'bbox' (x0,y0,x1,y1)
        and 'label' (e.g., 'text', 'table', 'figure', 'header').
        """
        if not self.initialized or not self.model:
            # Fallback: treat whole image as one text region
            return [{"bbox": [0, 0, 1, 1], "label": "text"}]

        try:
            # Read image
            img = cv2.imread(str(image_path))
            if img is None:
                logger.warning(f"Could not read image: {image_path}. Treating as single region.")
                return [{"bbox": [0, 0, 1, 1], "label": "text"}]

            # Run prediction
            det_res = self.model.predict(img, imgsz=1024, conf=0.2, device="cpu")

            regions = []
            if len(det_res) > 0 and hasattr(det_res[0], 'boxes') and det_res[0].boxes is not None:
                boxes = det_res[0].boxes
                if len(boxes) > 0:
                    # Extract normalized bounding boxes and class names
                    for box in boxes:
                        # Normalized coordinates (x1, y1, x2, y2) in range [0,1]
                        if hasattr(box, 'xyxyn'):
                            bbox = box.xyxyn[0].tolist()
                        else:
                            bbox = box.xyxy[0].tolist()
                        # Class label
                        cls_id = int(box.cls[0])
                        label = det_res[0].names[cls_id] if hasattr(det_res[0], 'names') else 'unknown'
                        regions.append({"bbox": bbox, "label": label})

            if not regions:
                # No regions detected – treat whole page as text block
                return [{"bbox": [0, 0, 1, 1], "label": "text"}]

            return regions

        except Exception as e:
            logger.warning(f"Layout detection failed for {image_path}: {e}. Treating as single region.")
            return [{"bbox": [0, 0, 1, 1], "label": "text"}]


# ----------------------------------------------------------------------------
# DataIngestionEngine
# ----------------------------------------------------------------------------

class DataIngestionEngine:
    """
    ETL Ingestion Engine with document classification, layout detection, and cleaning.
    """

    CHUNK_MAX_CHARS = 800
    CHUNK_OVERLAP_RATIO = 0.1
    SUPPORTED_EXT = {".pdf", ".docx", ".doc", ".txt", ".rtf", ".xlsx", ".xls", ".jpg", ".jpeg", ".png"}
    DOCX_INTERNAL_PATTERNS = {"themeManager.xml", "core.xml", "app.xml", "custom.xml"}

    def __init__(
            self,
            raw_dir: Path = Path("project_data_std/raw"),
            processed_dir: Path = Path("project_data_std/processed"),
            use_unstructured: bool = False,
            enable_layout: bool = False,
            ocr_engine: str = "tesseract",
            layout_model_path: Optional[Path] = None,
    ):
        # Преобразуем строки в Path, если необходимо
        self.raw_dir = Path(raw_dir) if not isinstance(raw_dir, Path) else raw_dir
        self.processed_dir = Path(processed_dir) if not isinstance(processed_dir, Path) else processed_dir
        self.use_unstructured = use_unstructured and UNSTRUCTURED_AVAILABLE
        self.enable_layout = enable_layout
        self.ocr_engine = ocr_engine.lower()
        self.layout_model_path = Path(layout_model_path) if layout_model_path and not isinstance(layout_model_path,
                                                                                                 Path) else layout_model_path

        self.chunks_file = self.processed_dir / "chunks" / "documents.jsonl"
        self.glossary_file = self.processed_dir / "glossary_parsed.json"

        self.stats = {
            "processed_files": 0,
            "failed_files": 0,
            "skipped_files": 0,
            "total_chunks": 0,
            "glossary_terms": 0,
        }

        self.layout_detector = None
        if self.enable_layout:
            self.layout_detector = LayoutDetector(self.layout_model_path)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------
    def run(self) -> Dict[str, int]:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        (self.processed_dir / "chunks").mkdir(exist_ok=True)

        logger.info("🚀 Starting Data Ingestion...")
        all_chunks = []

        for file_path in self._iter_files():
            try:
                if file_path.name in self.DOCX_INTERNAL_PATTERNS:
                    logger.debug(f"⏭️ Skipping internal file: {file_path.name}")
                    self.stats["skipped_files"] += 1
                    continue

                chunks = self._process_file(file_path)
                all_chunks.extend(chunks)
                self.stats["processed_files"] += 1
            except Exception as e:
                logger.warning(f"⚠️ Failed {file_path.name}: {e}")
                self.stats["failed_files"] += 1
                continue

        if all_chunks:
            self._save_chunks(all_chunks)
        else:
            logger.warning("⚠️ No chunks generated — check input files")

        self._parse_glossary_if_exists()
        logger.info(f"✅ Ingestion complete. {self.stats}")
        return self.stats

    # -------------------------------------------------------------------------
    # File iteration & routing
    # -------------------------------------------------------------------------
    def _iter_files(self):
        for path in self.raw_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXT:
                yield path

    def _process_file(self, path: Path) -> List[Chunk]:
        ext = path.suffix.lower()
        if ext == ".pdf":
            return self._process_pdf(path)
        elif ext == ".docx":
            if self.use_unstructured:
                return self._extract_with_unstructured(path)
            else:
                return self._extract_docx(path)
        elif ext == ".doc":
            return self._extract_legacy_doc(path)
        elif ext in (".txt", ".rtf"):
            return self._extract_text(path)
        elif ext in (".xlsx", ".xls"):
            return self._extract_xlsx(path)
        elif ext in (".jpg", ".jpeg", ".png"):
            return self._extract_image(path)
        return []

    # -------------------------------------------------------------------------
    # PDF handling with classification
    # -------------------------------------------------------------------------
    def _is_text_pdf(self, path: Path) -> bool:
        try:
            doc = pymupdf.open(path)
            for page_num, page in enumerate(doc):
                if page_num >= 3:
                    text = page.get_text("text")
                    if text.strip():
                        doc.close()
                        return True
            doc.close()
            return False
        except Exception:
            return False

    def _process_pdf(self, path: Path) -> List[Chunk]:
        if self._is_text_pdf(path):
            logger.debug(f"Text-based PDF: {path.name}")
            if self.use_unstructured:
                return self._extract_with_unstructured(path)
            else:
                return self._extract_pdf_text(path)
        else:
            logger.debug(f"Scanned PDF (will OCR): {path.name}")
            return self._extract_pdf_with_ocr(path)

    def _extract_pdf_text(self, path: Path) -> List[Chunk]:
        doc = pymupdf.open(path)
        chunks = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if not text.strip():
                continue
            meta_base = {"source_file": str(path.relative_to(self.raw_dir)), "page": page_num + 1}
            chunks.extend(self._chunk_text(text, meta_base, block_type="pdf_page"))
        doc.close()
        return chunks

    def _extract_pdf_with_ocr(self, path: Path) -> List[Chunk]:
        if not OCR_AVAILABLE:
            logger.warning(f"OCR not available, skipping scanned PDF: {path.name}")
            return []

        chunks = []
        try:
            doc = pymupdf.open(path)
            for page_num, page in enumerate(doc):
                # Render page to image
                pix = page.get_pixmap(dpi=150)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    pix.save(tmp.name)
                    tmp_path = Path(tmp.name)

                # Determine regions (whole page or detected layouts)
                regions = [{"bbox": [0, 0, 1, 1], "label": "text"}]
                if self.enable_layout and self.layout_detector:
                    regions = self.layout_detector.detect(tmp_path)

                page_chunks = []
                for region in regions:
                    # For now we OCR the whole page and assign the same text to each region.
                    # A better implementation would crop the image per region before OCR.
                    text = self._image_to_text(tmp_path)
                    if text.strip():
                        meta_base = {
                            "source_file": str(path.relative_to(self.raw_dir)),
                            "page": page_num + 1,
                            "bbox": {k: v for k, v in zip(["x0", "y0", "x1", "y1"], region["bbox"])},
                            "layout_class": region["label"]
                        }
                        page_chunks.extend(self._chunk_text(text, meta_base, block_type="layout_" + region["label"]))
                tmp_path.unlink()
                chunks.extend(page_chunks)
            doc.close()
        except Exception as e:
            logger.warning(f"Failed OCR on {path.name}: {e}")
        return chunks

    def _image_to_text(self, img_path: Path) -> str:
        """
        Run OCR on image using selected engine.
        Currently only tesseract is fully supported.
        """
        if self.ocr_engine == "tesseract" or self.ocr_engine not in ("surya", "doctr"):
            try:
                img = Image.open(img_path)
                raw_text = pytesseract.image_to_string(img, lang='rus+eng')
                return self._clean_ocr_text(raw_text)
            except Exception as e:
                logger.warning(f"Tesseract OCR failed: {e}")
                return ""
        else:
            logger.warning(f"OCR engine {self.ocr_engine} not fully implemented, falling back to tesseract")
            original = self.ocr_engine
            self.ocr_engine = "tesseract"
            result = self._image_to_text(img_path)
            self.ocr_engine = original
            return result

    # -------------------------------------------------------------------------
    # OCR post‑processing and cleaning
    # -------------------------------------------------------------------------
    def _clean_ocr_text(self, text: str) -> str:
        if not text:
            return ""
        text = self._replace_formulas(text)
        lines = text.splitlines()
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if re.fullmatch(r'[\W\d_]+', stripped) and len(stripped) < 3:
                continue
            line = re.sub(r'(.)\1{9,}', r'\1\1', line)
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines)

    def _replace_formulas(self, text: str) -> str:
        patterns = [
            r'\^[^{]*?\{[^}]*\}', r'_\{[^}]*\}', r'\\[a-zA-Z]+', r'\$[^\$]+\$',
            r'\[[^\]]+\]', r'\([^()]*\)[+*/^-]', r'[0-9]+[+\-*/][0-9]+',
            r'[A-Za-z][0-9]+', r'[0-9]+[A-Za-z]'
        ]
        combined = '|'.join(patterns)
        text = re.sub(combined, '[FORMULA]', text, flags=re.IGNORECASE)
        text = re.sub(r'(\[FORMULA\][\s\n]*)+', '[FORMULA] ', text)
        return text

    # -------------------------------------------------------------------------
    # Existing extractors (docx, legacy doc, text, xlsx, image)
    # -------------------------------------------------------------------------
    def _extract_docx(self, path: Path) -> List[Chunk]:
        try:
            doc = Document(path)
        except Exception as e:
            logger.warning(f"⚠️ Could not open DOCX {path.name}: {e}")
            return []
        full_text = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        if not full_text:
            return []
        text = "\n\n".join(full_text)
        text = self._replace_formulas(text)
        meta_base = {"source_file": str(path.relative_to(self.raw_dir))}
        return self._chunk_text(text, meta_base, block_type="docx_paragraph")

    def _extract_legacy_doc(self, path: Path) -> List[Chunk]:
        if not path.exists() or not path.is_file():
            logger.warning(f"⏭️ File not found or is directory: {path.name}")
            return []
        if shutil.which("antiword"):
            try:
                result = subprocess.run(
                    ["antiword", "-i", "1", "-s", "-m", "UTF-8", str(path)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True
                )
                if result.stdout.strip():
                    text = self._replace_formulas(result.stdout)
                    meta_base = {"source_file": str(path.relative_to(self.raw_dir))}
                    return self._chunk_text(text, meta_base, block_type="legacy_doc")
            except Exception:
                pass
        for enc in ["utf-8", "cp1251", "koi8-r", "latin-1"]:
            try:
                text = path.read_text(encoding=enc, errors="ignore")
                if text.strip() and any(c.isalpha() for c in text):
                    text = self._replace_formulas(text)
                    logger.info(f"⚠️ Read {path.name} as text (encoding: {enc})")
                    meta_base = {"source_file": str(path.relative_to(self.raw_dir))}
                    return self._chunk_text(text, meta_base, block_type="legacy_doc_fallback")
            except Exception:
                continue
        logger.warning(f"⏭️ Could not extract text from {path.name} (skipping)")
        return []

    def _extract_text(self, path: Path) -> List[Chunk]:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            text = path.read_text(encoding="cp1251", errors="ignore")
        if path.suffix.lower() == ".rtf":
            text = re.sub(r"\{[^}]*\}|\\[a-z]+\d*|[{}]", "", text)
        text = self._replace_formulas(text)
        if not text.strip():
            return []
        meta_base = {"source_file": str(path.relative_to(self.raw_dir))}
        return self._chunk_text(text, meta_base, block_type="text_file")

    def _extract_xlsx(self, path: Path) -> List[Chunk]:
        try:
            df_list = pd.read_excel(path, sheet_name=None, engine="openpyxl")
        except Exception as e:
            logger.warning(f"⚠️ Could not read XLSX {path.name}: {e}")
            return []
        chunks = []
        for sheet_name, df in df_list.items():
            text_rows = []
            for _, row in df.iterrows():
                text_rows.append(" | ".join(str(v).strip() for v in row if pd.notna(v)))
            text = "\n".join(text_rows)
            if text.strip():
                text = self._replace_formulas(text)
                meta_base = {"source_file": str(path.relative_to(self.raw_dir)), "sheet": sheet_name}
                chunks.extend(self._chunk_text(text, meta_base, block_type="excel_row"))
        return chunks

    def _extract_image(self, path: Path) -> List[Chunk]:
        if not OCR_AVAILABLE:
            logger.warning(f"OCR not available, skipping image: {path.name}")
            return []
        try:
            text = self._image_to_text(path)
            if not text.strip():
                return []
            meta_base = {"source_file": str(path.relative_to(self.raw_dir))}
            return self._chunk_text(text, meta_base, block_type="image_ocr")
        except Exception as e:
            logger.warning(f"OCR failed for {path.name}: {e}")
            return []

    # -------------------------------------------------------------------------
    # Unstructured integration (optional)
    # -------------------------------------------------------------------------
    def _extract_with_unstructured(self, path: Path) -> List[Chunk]:
        if not UNSTRUCTURED_AVAILABLE:
            logger.warning("Unstructured not installed, falling back to default extractor")
            if path.suffix.lower() == ".pdf":
                return self._extract_pdf_text(path) if self._is_text_pdf(path) else self._extract_pdf_with_ocr(path)
            elif path.suffix.lower() == ".docx":
                return self._extract_docx(path)
            return []
        try:
            elements = partition(filename=str(path), strategy="auto")
            full_text = "\n\n".join(str(el) for el in elements if str(el).strip())
            full_text = self._replace_formulas(full_text)
            if not full_text:
                return []
            meta_base = {"source_file": str(path.relative_to(self.raw_dir))}
            return self._chunk_text(full_text, meta_base, block_type="unstructured")
        except Exception as e:
            logger.warning(f"Unstructured failed for {path.name}: {e}")
            if path.suffix.lower() == ".pdf":
                return self._extract_pdf_text(path) if self._is_text_pdf(path) else self._extract_pdf_with_ocr(path)
            elif path.suffix.lower() == ".docx":
                return self._extract_docx(path)
            return []

    # -------------------------------------------------------------------------
    # Chunking & enrichment
    # -------------------------------------------------------------------------
    def _chunk_text(self, text: str, meta_base: Dict, block_type: str = "paragraph") -> List[Chunk]:
        if not text.strip():
            return []
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            paragraphs = [text]
        chunks = []
        current_chunk = []
        current_len = 0
        idx = 0
        overlap_size = int(self.CHUNK_MAX_CHARS * self.CHUNK_OVERLAP_RATIO)
        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > self.CHUNK_MAX_CHARS and current_chunk:
                content = "\n\n".join(current_chunk)
                chunks.append(self._create_chunk(content, meta_base, block_type, idx))
                overlap = []
                overlap_len = 0
                for p in reversed(current_chunk):
                    if overlap_len + len(p) > overlap_size:
                        break
                    overlap.append(p)
                    overlap_len += len(p)
                current_chunk = list(reversed(overlap))
                current_len = overlap_len
                idx += 1
            current_chunk.append(para)
            current_len += para_len
        if current_chunk:
            content = "\n\n".join(current_chunk)
            chunks.append(self._create_chunk(content, meta_base, block_type, idx))
        return chunks

    def _create_chunk(self, content: str, meta_base: Dict, block_type: str, index: int) -> Chunk:
        content_hash = hashlib.md5(content.encode()).hexdigest()[:8]
        safe_source = meta_base["source_file"].replace("/", "_").replace("\\", "_")
        chunk_id = f"{safe_source}_{block_type}_{index}_{content_hash}"
        date_match = re.search(r"(\d{2}\.\d{2}\.\d{4}|\d{4})", meta_base.get("source_file", ""))
        validity_date = date_match.group(1) if date_match else None
        metadata = ChunkMetadata(
            source_file=meta_base["source_file"],
            page=meta_base.get("page"),
            block_type=block_type,
            chunk_index=index,
            char_count=len(content),
            validity_date=validity_date,
            bbox=meta_base.get("bbox"),
            layout_class=meta_base.get("layout_class")
        )
        return Chunk(chunk_id=chunk_id, content=content, metadata=metadata)

    # -------------------------------------------------------------------------
    # Glossary handling
    # -------------------------------------------------------------------------
    def _parse_glossary_if_exists(self):
        glossary_dir = self.raw_dir / "glossary"
        candidate_1 = glossary_dir / "codes_and_abbreviations.docx"
        candidate_2 = glossary_dir / "Коды и сокращения.docx"
        glossary_path = None
        if candidate_1.exists() and candidate_1.is_file():
            glossary_path = candidate_1
        elif candidate_2.exists() and candidate_2.is_file():
            glossary_path = candidate_2
        else:
            fallback = list(glossary_dir.glob("*.docx"))
            if fallback:
                glossary_path = fallback[0]
        if glossary_path and glossary_path.is_file():
            try:
                glossary = self._parse_glossary(glossary_path)
                self.glossary_file.parent.mkdir(parents=True, exist_ok=True)
                self.glossary_file.write_text(json.dumps(glossary, ensure_ascii=False, indent=2), encoding="utf-8")
                self.stats["glossary_terms"] = len(glossary)
                logger.info(f"📖 Glossary parsed: {len(glossary)} terms")
            except Exception as e:
                logger.warning(f"⚠️ Failed to parse glossary: {e}")
        else:
            logger.warning(f"⚠️ Glossary file not found in {glossary_dir}")

    def _parse_glossary(self, path: Path) -> Dict[str, str]:
        if not path.is_file():
            raise ValueError(f"Glossary path is not a file: {path}")
        doc = Document(path)
        glossary = {}
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if len(cells) >= 2 and cells[0] and cells[1]:
                    glossary[cells[0]] = cells[1]
        if not glossary:
            for para in doc.paragraphs:
                text = para.text.strip()
                if ":" in text:
                    parts = text.split(":", 1)
                    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                        glossary[parts[0].strip()] = parts[1].strip()
                elif "\t" in text:
                    parts = text.split("\t", 1)
                    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                        glossary[parts[0].strip()] = parts[1].strip()
        return glossary

    def _save_chunks(self, chunks: List[Chunk]) -> None:
        count = 0
        with open(self.chunks_file, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(chunk.model_dump_json() + "\n")
                count += 1
        self.stats["total_chunks"] = count
        logger.info(f"💾 Saved {count} chunks to {self.chunks_file}")