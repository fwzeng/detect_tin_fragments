# Required libraries
# Core (required):
#   pip install pdfminer.six python-docx openpyxl pandas pillow pytesseract striprtf
#   pip install extract-msg beautifulsoup4 opencv-python-headless xlrd
#
# For image OCR (tesseract must be installed separately):
#   Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
#   Linux: sudo apt-get install tesseract-ocr
#   Mac: brew install tesseract
#
# Optional (for additional file types):
#   pip install python-pptx          # PowerPoint files (.pptx, .pot, .pps)
#   pip install python-docx2txt      # Old Word format (.doc)
#   pip install xlrd                 # Older Excel formats (fallback)
#   pip install mailbox              # Email archives (.mbox) - usually built-in
#   pip install pypdf               
#
# Note: Some features will gracefully degrade if optional libraries are not installed

from pathlib import Path
from typing import List, Optional
import pandas as pd
import json
import os
from multiprocessing import Process, Queue
import traceback
import time
import subprocess
import tempfile
import zipfile
import re
import warnings
warnings.filterwarnings('ignore')

# ---------- TXT ----------

def extract_txt(path: Path) -> str:
    return path.read_text(errors="ignore")


# ---------- PDF ----------

def extract_pdf(path: Path) -> str:
    from pdfminer.high_level import extract_text
    return extract_text(path)


# ---------- DOCX ----------

def extract_docx(path: Path) -> str:
    from docx import Document
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


# ---------- XLSX / XLA / XLTX ----------

def extract_xlsx_via_libreoffice(path: Path) -> str:
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            SOFFICE,
            "--headless",
            "--convert-to", "txt",
            "--outdir", tmpdir,
            str(path)
        ]
        try:
            subprocess.run(cmd, timeout=120, check=True)
        except Exception:
            return "[EXTRACTION_ERROR] LibreOffice failed XLSX"

        files = list(Path(tmpdir).glob("*.txt"))
        if not files:
            return "[EXTRACTION_ERROR] LibreOffice produced no XLSX output"

        return files[0].read_text(errors="ignore")


def extract_xlsx_raw_xml(path: Path) -> str:
    texts = []

    try:
        with zipfile.ZipFile(path) as z:
            # Read shared strings first
            shared = []
            if "xl/sharedStrings.xml" in z.namelist():
                xml = z.read("xl/sharedStrings.xml").decode("utf-8", errors="ignore")
                shared = re.findall(r"<t[^>]*>(.*?)</t>", xml)

            # Read all sheets
            for name in z.namelist():
                if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                    xml = z.read(name).decode("utf-8", errors="ignore")

                    # Extract direct inline text
                    texts += re.findall(r"<t[^>]*>(.*?)</t>", xml)

                    # Extract shared string references
                    for idx in re.findall(r'<v>(\d+)</v>', xml):
                        i = int(idx)
                        if i < len(shared):
                            texts.append(shared[i])

            # Extract metadata
            for name in ["docProps/core.xml", "docProps/custom.xml"]:
                if name in z.namelist():
                    xml = z.read(name).decode("utf-8", errors="ignore")
                    texts += re.findall(r">([^<>]{3,})<", xml)

    except Exception as e:
        return f"[EXTRACTION_ERROR] ZIP read failed: {e}"

    # Clean garbage
    texts = [t.strip() for t in texts if len(t.strip()) > 2]

    return "\n".join(texts) if texts else "[EXTRACTION_ERROR] No text in XLSX XML"


def extract_xlsx(path: Path) -> str:
    rows = []
    ext = path.suffix.lower()

    # 0️⃣ Legacy Binary Handler (.xla, .xls)
    if ext in [".xla", ".xls"]:
        try:
            import xlrd
            # Formatting_info=False is faster and avoids some errors with old files
            book = xlrd.open_workbook(path, formatting_info=False)
            for sheet in book.sheets():
                for row_idx in range(sheet.nrows):
                    # Extract values from each cell in the row
                    row_values = [str(sheet.cell_value(row_idx, col_idx)) 
                                 for col_idx in range(sheet.ncols) 
                                 if sheet.cell_value(row_idx, col_idx) is not None]
                    line = "\t".join(row_values)
                    if line.strip():
                        rows.append(line)
            if rows:
                return "\n".join(rows)
        except Exception as e:
            # If xlrd fails, we still have the LibreOffice fallback below
            pass

    # 1️⃣ openpyxl (Standard modern XLSX)
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                line = "\t".join(str(c) for c in row if c is not None)
                if line.strip():
                    rows.append(line)
        wb.close()
        if rows:
            return "\n".join(rows)
    except Exception:
        pass

    # 2️⃣ pandas fallback
    try:
        # Note: Added a check here to use 'xlrd' engine for .xla if needed
        engine = "xlrd" if ext in [".xla", ".xls"] else "openpyxl"
        excel = pd.ExcelFile(path, engine=engine)
        for s in excel.sheet_names:
            df = pd.read_excel(excel, sheet_name=s, dtype=str)
            rows.append(df.to_csv(sep="\t", index=False))
        if rows:
            return "\n".join(rows)
    except Exception:
        pass

    # 3️⃣ LibreOffice (The "Heavy Lifter" for legacy/broken files)
    text = extract_xlsx_via_libreoffice(path)
    if not text.startswith("[EXTRACTION_ERROR]"):
        return text

    # 4️⃣ Raw ZIP scrape (Only works for XML formats)
    if ext not in [".xla", ".xls"]:
        text = extract_xlsx_raw_xml(path)
        if text.strip():
            return text

    return f"[EXTRACTION_ERROR] All extraction methods failed for {ext}"


# ---------- CSV ----------

def extract_csv(path: Path) -> str:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df.to_csv(index=False)


# ---------- RTF ----------

def extract_rtf(path: Path) -> str:
    from striprtf.striprtf import rtf_to_text
    return rtf_to_text(path.read_text(errors="ignore"))


# ---------- HTML ----------

def extract_html(path: Path) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(errors="ignore"), "html.parser")
    return soup.get_text(separator="\n")


# ---------- MSG (Outlook email) ----------

def extract_msg(path: Path) -> str:
    """Extract text from Outlook .msg files"""
    try:
        import extract_msg
        msg = extract_msg.Message(path)
        msg.process()
        parts = [
            f"Subject: {msg.subject or ''}",
            f"From: {msg.sender or ''}",
            f"To: {msg.to or ''}",
            f"CC: {msg.cc or ''}",
            f"Body: {msg.body or ''}",
        ]
        return "\n".join(parts)
    except Exception as e:
        return f"[EXTRACTION_ERROR] {str(e)}"


# ---------- MBOX (Email archive) ----------

def extract_mbox(path: Path) -> str:
    """Extract text from mbox email archive files"""
    try:
        import mailbox
        import email
        
        messages = []
        mbox = mailbox.mbox(str(path)) if path.suffix.lower() == '.mbox' else mailbox.mbox(str(path))
        
        for msg in mbox:
            parts = []
            parts.append(f"From: {msg.get('From', '')}")
            parts.append(f"To: {msg.get('To', '')}")
            parts.append(f"Subject: {msg.get('Subject', '')}")
            parts.append(f"Date: {msg.get('Date', '')}")
            
            # Get body
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        try:
                            body += part.get_payload(decode=True).decode('utf-8', errors='ignore')
                        except:
                            pass
            else:
                try:
                    body = msg.get_payload(decode=True).decode('utf-8', errors='ignore')
                except:
                    body = str(msg.get_payload())
            
            parts.append(f"Body: {body}")
            messages.append("\n".join(parts))
        
        return "\n\n---\n\n".join(messages)
    except Exception as e:
        return f"[EXTRACTION_ERROR] {str(e)}"


# ---------- DOC (Old Word format) ----------

SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"

def extract_doc_via_libreoffice(path: Path) -> str:
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            SOFFICE,
            "--headless",
            "--convert-to", "txt",
            "--outdir", tmpdir,
            str(path)
        ]

        try:
            subprocess.run(cmd, timeout=120, check=True)
        except subprocess.TimeoutExpired:
            return "[EXTRACTION_ERROR] LibreOffice timeout"
        except Exception as e:
            return f"[EXTRACTION_ERROR] LibreOffice failed: {e}"

        # Wait for output file
        tmpdir = Path(tmpdir)
        for _ in range(50):
            files = list(tmpdir.glob("*.txt"))
            if files:
                return files[0].read_text(errors="ignore")
            time.sleep(0.1)

        return "[EXTRACTION_ERROR] LibreOffice produced no output"


def extract_doc(path: Path) -> str:
    """
    Robust extraction for legacy .doc files.
    Handles:
    - UTF-16 text (with or without BOM)
    - UTF-8 / ANSI text
    - Real binary Word .doc
    """

    try:
        raw = path.read_bytes()
    except Exception as e:
        return f"[EXTRACTION_ERROR] Cannot read file bytes: {e}"

    if raw.startswith(b"\xD0\xCF\x11\xE0"):
        return extract_doc_via_libreoffice(path)

    for enc in ("utf-16-le", "utf-16-be", "utf-8", "cp1252"):
        text = raw.decode(enc, errors="ignore")
        if text.strip():
            return text

    return extract_doc_via_libreoffice(path)


# ---------- DOCM / DOTM (Word with macros) ----------

def extract_docm(path: Path) -> str:
    """Extract text from .docm and .dotm files (Word with macros)"""
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        # Try docx2txt as fallback
        try:
            import docx2txt
            return docx2txt.process(str(path))
        except:
            return f"[EXTRACTION_ERROR] {str(e)}"


# ---------- PPTX / POT / PPS (PowerPoint) ----------

def extract_pptx_via_libreoffice(path: Path) -> str:
    """Converts .pps/.pot to PDF first, then extracts text for better reliability."""
    if not os.path.exists(SOFFICE):
        return "[EXTRACTION_ERROR] LibreOffice (soffice.exe) not found."

    with tempfile.TemporaryDirectory() as temp_dir:
        try:
            # 1. Convert PowerPoint to PDF (much more stable for .pps/.pot)
            result = subprocess.run([
                SOFFICE,
                "--headless",
                "--convert-to", "pdf",
                "--outdir", temp_dir,
                str(path)
            ], capture_output=True, text=True, timeout=40)

            if result.returncode != 0:
                return f"[EXTRACTION_ERROR] LibreOffice PDF conversion failed: {result.stderr}"

            # 2. Locate the generated PDF
            pdf_path = Path(temp_dir) / f"{path.stem}.pdf"
            
            if pdf_path.exists():
                # 3. Use your existing PDF extractor to get the text
                # If extract_pdf isn't available in this scope, use this fallback:
                try:
                    import pypdf
                    reader = pypdf.PdfReader(pdf_path)
                    text = ""
                    for page in reader.pages:
                        text += page.extract_text() + "\n"
                    return text.strip()
                except ImportError:
                    return "[EXTRACTION_ERROR] pypdf library required for PDF fallback."
            
            return "[EXTRACTION_ERROR] PDF output file was not found."

        except Exception as e:
            return f"[EXTRACTION_ERROR] LibreOffice/PDF processing error: {str(e)}"

def extract_pptx(path: Path) -> str:
    """Main PowerPoint extractor: Handles .pptx, .pps, .pot, etc."""
    
    # 1️⃣ Primary Method: python-pptx (Fast, for XML-based formats)
    try:
        from pptx import Presentation
        prs = Presentation(path)
        text_runs = []
        for slide_num, slide in enumerate(prs.slides, 1):
            text_runs.append(f"--- Slide {slide_num} ---")
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    text_runs.append(shape.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = " | ".join(cell.text for cell in row.cells)
                        if row_text.strip():
                            text_runs.append(row_text)
        if text_runs:
            return "\n".join(text_runs)
    except Exception:
        # Expected to fail for legacy binary (.pps, .pot)
        pass

    # 2️⃣ Secondary Method: LibreOffice (Reliable, for Binary formats)
    text = extract_pptx_via_libreoffice(path)
    if not text.startswith("[EXTRACTION_ERROR]"):
        return text

    return f"[EXTRACTION_ERROR] Failed to extract from {path.suffix} using all methods."


# ---------- ODT (OpenDocument Text) ----------

def extract_odt(path: Path) -> str:
    """Extract text from OpenDocument Text files"""
    try:
        import zipfile
        import xml.etree.ElementTree as ET
        
        # ODT files are ZIP archives containing XML
        with zipfile.ZipFile(path, 'r') as zip_ref:
            # Get content.xml which contains the text
            try:
                content = zip_ref.read('content.xml')
                root = ET.fromstring(content)
                
                # Extract text from all text nodes
                text_parts = []
                for elem in root.iter():
                    if elem.text and elem.text.strip():
                        text_parts.append(elem.text.strip())
                
                return "\n".join(text_parts) if text_parts else "[EXTRACTION_ERROR] No text found in ODT file"
            except KeyError:
                return "[EXTRACTION_ERROR] content.xml not found in ODT file"
    except Exception as e:
        return f"[EXTRACTION_ERROR] {str(e)}"


# ---------- XML ----------

def extract_xml(path: Path) -> str:
    """Extract text from XML files"""
    try:
        from bs4 import BeautifulSoup
        # Try parsing as XML/HTML
        content = path.read_text(errors='ignore')
        soup = BeautifulSoup(content, 'xml')  # Use 'xml' parser for XML files
        return soup.get_text(separator="\n", strip=True)
    except Exception as e:
        try:
            # Fallback: Simple text extraction
            import xml.etree.ElementTree as ET
            tree = ET.parse(path)
            root = tree.getroot()
            text_parts = []
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    text_parts.append(elem.text.strip())
            return "\n".join(text_parts) if text_parts else "[EXTRACTION_ERROR] No text found in XML"
        except:
            return f"[EXTRACTION_ERROR] {str(e)}"


# ---------- IMAGE (OCR) ----------

import numpy as np
import cv2
import pytesseract
import tifffile  # pip install tifffile
from PIL import Image, ImageSequence
from pathlib import Path

def _ocr_tiff_document(gray_array):
    """High-performance OCR preprocessing for grayscale numpy arrays."""
    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray_array)

    # Sharpen
    blur = cv2.GaussianBlur(enhanced, (0,0), 1.0)
    sharp = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)

    # Upscale for Tesseract
    sharp = cv2.resize(sharp, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    config = "--psm 4 --oem 3 --dpi 300"
    return pytesseract.image_to_string(sharp, config=config, timeout=120)

def extract_image(path: Path) -> str:
    path_str = str(path)
    ext = path.suffix.lower()
    full_text = []

    try:
        # ---------- CASE 1: TIFF HANDLING (The "Hanging" culprit) ----------
        if ext in [".tif", ".tiff"]:
            print(f"Detected TIFF: {path.name}. Using tifffile engine...")
            
            # tifffile.imread handles multi-page and CMYK more reliably than PIL
            with tifffile.TiffFile(path_str) as tif:
                for i, page in enumerate(tif.pages):
                    data = page.asarray() # Load raw page data
                    
                    # Handle CMYK (4 channels)
                    if len(data.shape) == 3 and data.shape[2] == 4:
                        # Extract the K channel and invert (Text becomes black on white)
                        gray = 255 - data[:, :, 3]
                    # Handle standard RGB or Grayscale
                    elif len(data.shape) == 3:
                        gray = cv2.cvtColor(data, cv2.COLOR_RGB2GRAY)
                    else:
                        gray = data

                    text = _ocr_tiff_document(gray)
                    page_label = f"--- Page {i+1} ---\n" if len(tif.pages) > 1 else ""
                    full_text.append(page_label + text)

        # ---------- CASE 2: JPG/PNG/OTHERS ----------
        else:
            with Image.open(path) as img:
                for i, frame in enumerate(ImageSequence.Iterator(img)):
                    gray = np.array(frame.convert("L"))
                    text = pytesseract.image_to_string(gray, config="--psm 6")
                    full_text.append(text)

        combined = "\n\n".join(full_text)
        return combined if combined.strip() else "[ERROR] No text extracted"

    except Exception as e:
        return f"[ERROR] Script failed at extraction: {str(e)}"


EXTRACTOR_MAP = {
    ".txt": extract_txt,
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".doc": extract_doc,
    ".docm": extract_docm,
    ".dotm": extract_docm,
    ".xlsx": extract_xlsx,
    ".xla": extract_xlsx,
    ".xltx": extract_xlsx,
    ".csv": extract_csv,
    ".rtf": extract_rtf,
    ".html": extract_html,
    ".htm": extract_html,
    ".xml": extract_xml,
    ".msg": extract_msg,
    ".mbox": extract_mbox,
    ".pptx": extract_pptx,
    ".pot": extract_pptx,
    ".pps": extract_pptx,
    ".odt": extract_odt,
    ".jpg": extract_image,
    ".jpeg": extract_image,
    ".png": extract_image,
    ".tiff": extract_image,
    ".tif": extract_image,
}


def _subprocess_extract(extractor, path: Path, output_path: Path):
    try:
        text = extractor(path)
        output_path.write_text(text or "", encoding="utf-8", errors="ignore")
    except Exception as e:
        output_path.write_text(
            f"[EXTRACTION_ERROR] {e}",
            encoding="utf-8",
            errors="ignore"
        )


def extract_file(path: Path, timeout_seconds: int = 30) -> str:
    ext = path.suffix.lower()
    extractor = EXTRACTOR_MAP.get(ext)

    if not extractor:
        return f"[EXTRACTION_ERROR] No extractor for {ext}"

    with tempfile.TemporaryDirectory() as tmpdir:
        output_file = Path(tmpdir) / "result.txt"

        p = Process(
            target=_subprocess_extract,
            args=(extractor, path, output_file),
            daemon=True
        )

        p.start()
        p.join(timeout_seconds)

        if p.is_alive():
            p.terminate()
            return "[EXTRACTION_ERROR] Timeout"

        if not output_file.exists():
            return "[EXTRACTION_ERROR] No output produced"

        text = output_file.read_text(errors="ignore")
        if not text.strip():
            return "[EXTRACTION_ERROR] Empty result"

        return text


TIMEOUT_BY_EXT = {
    ".pdf": 30,
    ".msg": 20,
    ".mbox": 20,
    ".pptx": 20,
    ".xlsx": 15,
    ".doc": 15,
    ".jpg": 10,
    ".png": 10,
    ".tiff": 10,
}


DATASET_ROOT = Path(os.path.join(os.path.dirname(os.getcwd()), 'Data', 'EDRM_specific_data'))

def main():
    results = []
    stats = {
        "total_files": 0,
        "successful": 0,
        "failed": 0,
        "no_extractor": 0,
        "by_extension": {}
    }

    assert DATASET_ROOT.exists(), f"Dataset root does not exist: {DATASET_ROOT}"
    print(f"Scanning directory: {DATASET_ROOT}")
    print("Extracting text from files...\n")

    for file_path in sorted(DATASET_ROOT.rglob("*")):
        if not file_path.is_file():
            print(f"{file_path} is not a file.")
            continue
        
        stats["total_files"] += 1
        ext = file_path.suffix.lower()
        
        if ext not in stats["by_extension"]:
            stats["by_extension"][ext] = {"total": 0, "successful": 0, "failed": 0}
        
        stats["by_extension"][ext]["total"] += 1

        timeout = TIMEOUT_BY_EXT.get(ext, 10)
        text = extract_file(file_path, timeout_seconds=timeout)
        
        # Determine if extraction was successful
        if text.startswith("[EXTRACTION_ERROR]"):
            if "No extractor available" in text:
                stats["no_extractor"] += 1
            else:
                stats["failed"] += 1
                stats["by_extension"][ext]["failed"] += 1
        else:
            stats["successful"] += 1
            stats["by_extension"][ext]["successful"] += 1

        results.append({
            "path": str(file_path),
            "extension": ext,
            "text": text,
            "success": not text.startswith("[EXTRACTION_ERROR]"),
        })
        
        # Progress indicator
        if stats["total_files"] % 10 == 0:
            print(f"Processed {stats['total_files']} files... (Success: {stats['successful']}, Failed: {stats['failed']})")

    # Save results   
    output_file = "edrm_extracted_text.json"
    with open(output_file, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # Print statistics
    print("\n" + "="*80)
    print("EXTRACTION STATISTICS")
    print("="*80)
    print(f"Total files processed: {stats['total_files']}")
    print(f"Successful extractions: {stats['successful']} ({stats['successful']/max(stats['total_files'],1)*100:.1f}%)")
    print(f"Failed extractions: {stats['failed']} ({stats['failed']/max(stats['total_files'],1)*100:.1f}%)")
    print(f"No extractor available: {stats['no_extractor']} ({stats['no_extractor']/max(stats['total_files'],1)*100:.1f}%)")
    
    print("\nBy extension:")
    for ext, ext_stats in sorted(stats["by_extension"].items()):
        success_rate = ext_stats["successful"] / max(ext_stats["total"], 1) * 100
        print(f"  {ext or '(no extension)'}: {ext_stats['total']} files - {ext_stats['successful']} successful ({success_rate:.1f}%)")
    
    print(f"\nResults saved to: {output_file}")
    print("="*80)

if __name__ == "__main__":
    main()
