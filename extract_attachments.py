# Required libraries
# Core (required):
#   pip install pdfminer.six python-docx openpyxl pandas pillow pytesseract striprtf
#   pip install extract-msg beautifulsoup4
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

def extract_xlsx(path: Path) -> str:
    """Extract text from Excel files (xlsx, xla, xltx) with multiple fallback methods"""
    rows = []
    
    # Method 1: Try openpyxl (best for xlsx)
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                row_text = "\t".join(str(cell) for cell in row if cell is not None)
                if row_text.strip():
                    rows.append(row_text)
        wb.close()
        if rows:
            return "\n".join(rows)
    except Exception as e:
        pass

    
    # Method 2: Try pandas (good fallback, handles some corrupted files)
    try:
        # Try reading all sheets
        excel_file = pd.ExcelFile(path, engine='openpyxl')
        for sheet_name in excel_file.sheet_names:
            try:
                df = pd.read_excel(excel_file, sheet_name=sheet_name, dtype=str, keep_default_na=False)
                rows.append(f"Sheet: {sheet_name}")
                rows.append(df.to_csv(index=False, sep='\t'))
            except:
                continue
        if rows:
            return "\n".join(rows)
    except Exception as e:
        pass
    
    # Method 3: Try xlrd for older Excel formats
    try:
        import xlrd
        wb = xlrd.open_workbook(path)
        for sheet in wb.sheets():
            rows.append(f"Sheet: {sheet.name}")
            for row_idx in range(sheet.nrows):
                row_values = [str(cell.value) for cell in sheet.row(row_idx)]
                rows.append("\t".join(row_values))
        if rows:
            return "\n".join(rows)
    except Exception as e:
        last_error = str(e)
        pass
    
    # If all methods failed, return error
    return f"[EXTRACTION_ERROR] Unable to read workbook: could not read strings from {path}. This is most probably because the workbook source files contain some invalid XML. All extraction methods (openpyxl, pandas, xlrd) failed."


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

def extract_doc_via_libreoffice(path: Path) -> str:
    """
    Convert legacy .doc to text using LibreOffice headless mode.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            "soffice",
            "--headless",
            "--convert-to", "txt:Text",
            "--outdir", tmpdir,
            str(path)
        ]

        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30
        )

        if result.returncode != 0:
            return f"[EXTRACTION_ERROR] LibreOffice failed: {result.stderr.strip()}"

        output_files = list(Path(tmpdir).glob("*.txt"))
        if not output_files:
            return "[EXTRACTION_ERROR] LibreOffice produced no output file"

        text = output_files[0].read_text(errors="ignore")
        if not text.strip():
            return "[EXTRACTION_ERROR] LibreOffice produced empty output"

        return text


def looks_like_text(s: str) -> bool:
    if len(s.strip()) < 100:
        return False

    printable = sum(c.isprintable() for c in s)
    return printable / max(len(s), 1) > 0.9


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

    # STEP 1: Try UTF-16-LE directly (NO HEURISTICS)
    try:
        text = raw.decode("utf-16-le", errors="ignore")
        if looks_like_text(text):
            return text
    except Exception:
        pass

    # STEP 2: Try UTF-16-BE
    try:
        text = raw.decode("utf-16-be", errors="ignore")
        if looks_like_text(text):
            return text
    except Exception:
        pass

    # STEP 3: Try UTF-8 / Windows-1252
    for encoding in ("utf-8", "cp1252"):
        try:
            text = raw.decode(encoding, errors="ignore")
            if looks_like_text(text):
                return text
        except Exception:
            pass

    # STEP 4: LibreOffice (real Word binaries only)
    text = extract_doc_via_libreoffice(path)
    if not text.startswith("[EXTRACTION_ERROR]"):
        return text

    # STEP 5: antiword fallback
    try:
        result = subprocess.run(
            ["antiword", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
        return f"[EXTRACTION_ERROR] antiword failed: {result.stderr.strip()}"
    except FileNotFoundError:
        return "[EXTRACTION_ERROR] antiword not installed"
    except subprocess.TimeoutExpired:
        return "[EXTRACTION_ERROR] antiword timed out"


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

def extract_pptx(path: Path) -> str:
    """Extract text from PowerPoint files"""
    try:
        from pptx import Presentation
        prs = Presentation(path)
        text_runs = []
        
        for slide_num, slide in enumerate(prs.slides, 1):
            text_runs.append(f"--- Slide {slide_num} ---")
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    if shape.text.strip():
                        text_runs.append(shape.text)
                # Also check for tables
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = " | ".join(cell.text for cell in row.cells)
                        if row_text.strip():
                            text_runs.append(row_text)
        
        return "\n".join(text_runs) if text_runs else "[EXTRACTION_ERROR] No text found in presentation"
    except Exception as e:
        return f"[EXTRACTION_ERROR] {str(e)}"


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

def extract_image(path: Path) -> str:
    """Extract text from images using OCR with proper tesseract path handling"""
    try:
        from PIL import Image
        import pytesseract
        
        # Try to set tesseract path if not in PATH (common Windows issue)
        if os.name == 'nt':  # Windows
            # Common tesseract installation paths on Windows
            possible_paths = [
                r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
                r'C:\Users\{}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'.format(os.getenv('USERNAME', '')),
            ]
            for tesseract_path in possible_paths:
                if os.path.exists(tesseract_path):
                    pytesseract.pytesseract.tesseract_cmd = tesseract_path
                    break
        
        try:
            img = Image.open(path)
            # Convert to RGB if necessary (some formats like PNG with transparency)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            text = pytesseract.image_to_string(img)
            return text if text.strip() else "[EXTRACTION_ERROR] No text found in image"
        except Exception as e:
            return f"[EXTRACTION_ERROR] Image processing failed: {str(e)}"
    except ImportError:
        return "[EXTRACTION_ERROR] pytesseract or PIL not installed"
    except Exception as e:
        if "tesseract" in str(e).lower() or "not found" in str(e).lower():
            return "[EXTRACTION_ERROR] tesseract is not installed or it's not in your PATH. Please install Tesseract OCR and ensure it's in your system PATH."
        return f"[EXTRACTION_ERROR] {str(e)}"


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
