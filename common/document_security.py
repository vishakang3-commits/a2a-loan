"""
Forensic Document Analysis, QR Decoding & Domain Validation for MSME Udyam Certificates
and Bank Statement PDFs.

Uses PyMuPDF (fitz), OpenCV QRCodeDetector, pdfplumber, and optional pytesseract OCR.
Never claims PDF metadata, formatting, or QR decoding alone proves document authenticity.
"""

import io
import json
import os
import re
import shutil
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from common.ai_underwriter import (
    extract_bank_statement_with_gemini_vision,
    extract_missing_document_fields_with_gemini,
    inspect_bank_statement_visual_tampering_with_gemini,
)
from common.document_parser import (
    _clean_entity_name,
    _extract_labeled_value,
    extract_text_from_file_bytes,
    parse_bank_document,
    parse_currency_amount,
    parse_msme_document,
)

# Official Government of India allowlist for Udyam / MSME QR URLs
OFFICIAL_UDYAM_DOMAINS = {
    "udyamregistration.gov.in",
    "www.udyamregistration.gov.in",
    "msme.gov.in",
    "www.msme.gov.in",
    "dcmsme.gov.in",
    "www.dcmsme.gov.in",
    "services.india.gov.in",
    "apisetu.gov.in",
    "digilocker.gov.in",
    "www.digilocker.gov.in",
}

SUSPICIOUS_PDF_EDITORS = (
    "photoshop",
    "canva",
    "ilovepdf",
    "smallpdf",
    "sejda",
    "pdfescape",
    "foxit",
    "nitro",
    "gimp",
    "inkscape",
    "coreldraw",
    "acrobat pro",
    "camscanner",
    "photoshop",
    "ms paint",
    "microsoft word",
    "libreoffice",
    "pdf-xchange",
    "dochub",
    "lumin",
    "pdfsam",
)

UDYAM_REGEX = re.compile(r"^UDYAM-[A-Z]{2}-[0-9]{2}-[0-9]{7}$")


def _parse_pdf_date(raw_date: str) -> Optional[datetime]:
    """Parses PDF D:YYYYMMDDHHMMSS format into datetime when possible."""
    if not raw_date:
        return None
    m = re.search(r"D:(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", raw_date)
    if not m:
        return None
    try:
        return datetime(*[int(g) for g in m.groups()])
    except ValueError:
        return None


def inspect_pdf_forensics(content_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """
    Inspects PDF metadata, creation vs modification dates, embedded images, page counts,
    and overlapping layout/drawing anomalies using PyMuPDF (fitz).
    """
    indicators: List[str] = []
    metadata_summary: Dict[str, Any] = {
        "is_pdf": False,
        "page_count": 0,
        "embedded_image_count": 0,
        "creator": "",
        "producer": "",
        "creation_date": "",
        "mod_date": "",
    }

    is_pdf = (filename or "").lower().endswith(".pdf") or content_bytes.startswith(b"%PDF")
    if not is_pdf:
        return {
            **metadata_summary,
            "tampering_indicators": [],
            "tampering_risk": "LOW",
            "authenticity_disclaimer": "Non-PDF input; PDF forensic inspection skipped. Document parsing cannot prove issuer authenticity.",
        }

    metadata_summary["is_pdf"] = True
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=content_bytes, filetype="pdf")
        meta = doc.metadata or {}
        page_count = doc.page_count
        creator = (meta.get("creator") or "").strip()
        producer = (meta.get("producer") or "").strip()
        creation_raw = (meta.get("creationDate") or "").strip()
        mod_raw = (meta.get("modDate") or "").strip()

        total_images = 0
        blank_pages = 0
        overlay_anomalies = 0
        annotation_count = 0
        whiteout_rect_count = 0
        mixed_raster_text_pages = 0
        font_names = set()

        for p_idx in range(page_count):
            page = doc[p_idx]
            imgs = page.get_images(full=True)
            total_images += len(imgs)
            txt = (page.get_text("text") or "").strip()
            if not txt and len(imgs) == 0:
                blank_pages += 1

            # Check PDF editor annotations (FreeText, Square, Redact, Stamp, Ink)
            try:
                annots = list(page.annots() or [])
                for an in annots:
                    atype = (an.type[1] if an.type and len(an.type) > 1 else "").lower()
                    if atype in ("freetext", "square", "redact", "stamp", "ink", "polygon", "line"):
                        annotation_count += 1
            except Exception:
                pass

            # Check opaque white vector rectangles covering raster images / existing text (whiteout edits)
            try:
                if len(imgs) >= 1:
                    for drw in page.get_drawings() or []:
                        fill = drw.get("fill")
                        rect = drw.get("rect")
                        if fill and rect and len(fill) >= 3:
                            if fill[0] >= 0.94 and fill[1] >= 0.94 and fill[2] >= 0.94:
                                if rect.width >= 35 and rect.height >= 8 and rect.width < page.rect.width * 0.9:
                                    whiteout_rect_count += 1
                    # Sparse overlaid text typed on top of a scanned/raster image page
                    if 0 < len(txt) < 1200:
                        mixed_raster_text_pages += 1
            except Exception:
                pass

            # Check font diversity & potential bounding-box text overlaps
            try:
                page_dict = page.get_text("dict")
                prev_boxes = []
                for block in page_dict.get("blocks", []):
                    if block.get("type") == 0:
                        bbox = block.get("bbox")
                        for line in block.get("lines", []):
                            for span in line.get("spans", []):
                                if span.get("font"):
                                    font_names.add(span["font"])
                        if bbox:
                            x0, y0, x1, y1 = bbox
                            for px0, py0, px1, py1 in prev_boxes:
                                # Detect tightly overlapping independent text blocks
                                ix = max(0.0, min(x1, px1) - max(x0, px0))
                                iy = max(0.0, min(y1, py1) - max(y0, py0))
                                area = max(1.0, (x1 - x0) * (y1 - y0))
                                if (ix * iy) / area > 0.65:
                                    overlay_anomalies += 1
                            prev_boxes.append(bbox)
            except Exception:
                pass

        doc.close()

        metadata_summary.update(
            {
                "page_count": page_count,
                "embedded_image_count": total_images,
                "creator": creator,
                "producer": producer,
                "creation_date": creation_raw,
                "mod_date": mod_raw,
                "distinct_fonts": len(font_names),
            }
        )

        # 1. Check editing tools
        combined_tools = f"{creator} {producer}".lower()
        matched_editors = [ed for ed in SUSPICIOUS_PDF_EDITORS if ed in combined_tools]
        if matched_editors:
            indicators.append(f"PDF creator/producer matches editing/consumer tool: {', '.join(matched_editors)} ({creator or producer})")

        # 2. Check modification timestamp vs creation timestamp (> 60s gap)
        dt_create = _parse_pdf_date(creation_raw)
        dt_mod = _parse_pdf_date(mod_raw)
        if dt_create and dt_mod:
            diff_sec = (dt_mod - dt_create).total_seconds()
            if diff_sec > 120:
                indicators.append(f"PDF modified {int(diff_sec)}s after initial creation (Creation: {creation_raw}, Modified: {mod_raw})")
        elif mod_raw and not creation_raw:
            indicators.append("PDF has modification timestamp without creation timestamp")

        # 3. Missing / blank pages
        if page_count == 0:
            indicators.append("PDF contains zero pages")
        elif blank_pages > 0:
            indicators.append(f"PDF contains {blank_pages} blank/empty page(s)")

        # 4. Overlapping text blocks (common in edited PDFs)
        if overlay_anomalies > 0:
            indicators.append(f"Detected {overlay_anomalies} overlapping text block anomaly(ies) in PDF layout")

        # 5. Excessive fonts in a single statement/certificate
        if len(font_names) > 10:
            indicators.append(f"Abnormally high number of distinct fonts ({len(font_names)}) detected")

        # 6. Incremental PDF saves (multiple %%EOF markers or /Prev revisions)
        eof_count = content_bytes.count(b"%%EOF")
        if eof_count > 1:
            indicators.append(f"PDF contains {eof_count} incremental save revisions (edited and re-saved after creation)")

        # 7. Editor overlay annotations or whiteout rectangles
        if annotation_count > 0:
            indicators.append(f"Detected {annotation_count} PDF overlay annotation(s) (FreeText/Square/Redact)")
        if whiteout_rect_count > 0:
            indicators.append(f"Detected {whiteout_rect_count} opaque white cover rectangle(s) over scanned page content")
        if mixed_raster_text_pages > 0:
            indicators.append("Detected sparse vector text typed over rasterized page image (typical white-out text overlay)")

    except Exception as exc:
        indicators.append(f"PDF structure inspection warning: {str(exc)}")

    risk = "LOW"
    if len(indicators) >= 3 or any("modified" in i.lower() and "editing" in " ".join(indicators).lower() for i in indicators):
        risk = "HIGH"
    elif len(indicators) >= 1:
        risk = "MEDIUM"

    return {
        **metadata_summary,
        "tampering_indicators": indicators,
        "tampering_risk": risk,
        "authenticity_disclaimer": "PDF metadata, font, and layout checks do NOT prove a document is genuine or issuer-authenticated.",
    }


def _ocr_image_pil(pil_img: Image.Image) -> str:
    """Runs Tesseract OCR cleanly if the local Tesseract binary is available; returns '' otherwise."""
    try:
        import pytesseract

        if not shutil.which("tesseract"):
            win_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.path.exists(win_tess):
                pytesseract.pytesseract.tesseract_cmd = win_tess
        return (pytesseract.image_to_string(pil_img) or "").strip()
    except Exception:
        return ""


def _decode_qr_from_pil(pil_img: Image.Image) -> List[str]:
    """Detects and decodes QR codes from a PIL image using OpenCV QRCodeDetector."""
    decoded_values: List[str] = []
    try:
        import cv2

        rgb = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        detector = cv2.QRCodeDetector()

        def _try_detect(mat):
            found = []
            try:
                ok, infos, _, _ = detector.detectAndDecodeMulti(mat)
                if ok and infos:
                    found.extend([i.strip() for i in infos if i and i.strip()])
            except Exception:
                pass
            if not found:
                val, _, _ = detector.detectAndDecode(mat)
                if val and val.strip():
                    found.append(val.strip())
            return found

        decoded_values.extend(_try_detect(bgr))
        if not decoded_values:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            decoded_values.extend(_try_detect(gray))
        if not decoded_values:
            # Upscale small QR codes
            h, w = bgr.shape[:2]
            if max(h, w) < 1600:
                scaled = cv2.resize(bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                decoded_values.extend(_try_detect(scaled))
    except Exception:
        pass
    # Deduplicate preserving order
    return list(dict.fromkeys(decoded_values))


def _analyze_qr_payload(raw_qr: str, visible_udyam: str, visible_name: str) -> Dict[str, Any]:
    """Classifies QR payload (URL vs structured vs plain ID), validates govt domain allowlist, and compares with visible text."""
    qr_clean = (raw_qr or "").strip()
    content_type = "OTHER"
    hostname = ""
    domain_allowlisted = None
    qr_udyam = ""
    qr_name = ""

    parsed_url = urlparse(qr_clean)
    if parsed_url.scheme in ("http", "https") and parsed_url.netloc:
        content_type = "URL"
        hostname = (parsed_url.hostname or "").lower()
        domain_allowlisted = hostname in OFFICIAL_UDYAM_DOMAINS
        # Look for Udyam or name in query params or path
        qs = parse_qs(parsed_url.query)
        for k, vals in qs.items():
            for v in vals:
                m_u = re.search(r"UDYAM-[A-Z]{2}-[0-9]{2}-[0-9]{7}", v.upper())
                if m_u:
                    qr_udyam = m_u.group(0)
                if k.lower() in ("name", "enterprise", "enterprise_name") and v.strip():
                    qr_name = v.strip()
        if not qr_udyam:
            m_u = re.search(r"UDYAM-[A-Z]{2}-[0-9]{2}-[0-9]{7}", qr_clean.upper())
            if m_u:
                qr_udyam = m_u.group(0)
    elif qr_clean.startswith("{") and qr_clean.endswith("}"):
        content_type = "STRUCTURED_DATA"
        try:
            obj = json.loads(qr_clean)
            for k, v in obj.items():
                kl = str(k).lower()
                vs = str(v).strip()
                if "udyam" in kl or re.match(r"^UDYAM-[A-Z]{2}-[0-9]{2}-[0-9]{7}$", vs.upper()):
                    qr_udyam = vs.upper()
                elif any(x in kl for x in ("name", "enterprise", "business", "legal")):
                    qr_name = vs
        except Exception:
            pass
    elif "=" in qr_clean or ":" in qr_clean or "UDYAM-" in qr_clean.upper():
        content_type = "STRUCTURED_DATA" if ("=" in qr_clean or ":" in qr_clean or "\n" in qr_clean) else "PLAIN_ID"
        m_u = re.search(r"UDYAM-[A-Z]{2}-[0-9]{2}-[0-9]{7}", qr_clean.upper())
        if m_u:
            qr_udyam = m_u.group(0)
        m_n = re.search(r"(?:name|enterprise|business)\s*[:=]\s*([^\n;|]+)", qr_clean, re.IGNORECASE)
        if m_n:
            qr_name = m_n.group(1).strip()

    # Compare QR data against visible certificate text
    mismatches: List[str] = []
    if qr_udyam and visible_udyam and qr_udyam.upper() != visible_udyam.upper():
        mismatches.append(f"QR Udyam '{qr_udyam}' != Visible Udyam '{visible_udyam}'")
    if qr_name and visible_name:
        if " ".join(qr_name.lower().split()) != " ".join(visible_name.lower().split()):
            mismatches.append(f"QR Enterprise '{qr_name}' != Visible Enterprise '{visible_name}'")
    if content_type == "URL" and domain_allowlisted is False:
        mismatches.append(f"QR URL domain '{hostname}' is NOT on official Indian government MSME allowlist")

    if mismatches:
        match_result = "MISMATCH"
    elif qr_udyam or qr_name or (content_type == "URL" and domain_allowlisted):
        match_result = "MATCHED"
    else:
        match_result = "UNVERIFIABLE_PAYLOAD"

    return {
        "qr_detected": True,
        "qr_content_type": content_type,
        "qr_payload_preview": qr_clean[:120] + ("..." if len(qr_clean) > 120 else ""),
        "qr_hostname": hostname,
        "qr_domain_allowlisted": domain_allowlisted,
        "qr_extracted_udyam": qr_udyam,
        "qr_extracted_name": qr_name,
        "qr_certificate_match": match_result,
        "qr_mismatches": mismatches,
    }


def analyze_msme_certificate(content_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """
    Multi-layer Udyam MSME Certificate verification:
    - Accepts PDF, image (.png/.jpg/.jpeg/.webp), or text/pptx fallback.
    - Extracts visible text via PyMuPDF/OCR + decodes QR codes via OpenCV.
    - Validates Udyam format, QR domain allowlist, QR-vs-PDF consistency, and PDF forensics.
    - Never returns LIVE_VERIFIED without an authorized government API response.
    """
    fn_lower = (filename or "").lower()
    is_image = fn_lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")) or content_bytes.startswith((b"\x89PNG", b"\xff\xd8\xff"))
    is_pdf = fn_lower.endswith(".pdf") or content_bytes.startswith(b"%PDF")

    extracted_text = ""
    qr_values: List[str] = []
    forensics = inspect_pdf_forensics(content_bytes, filename)
    ocr_used = False

    if is_image:
        try:
            pil_img = Image.open(io.BytesIO(content_bytes))
            qr_values = _decode_qr_from_pil(pil_img)
            extracted_text = _ocr_image_pil(pil_img)
            ocr_used = True
        except Exception:
            pass
    elif is_pdf:
        try:
            import fitz

            doc = fitz.open(stream=content_bytes, filetype="pdf")
            page_texts = []
            for idx in range(doc.page_count):
                page = doc[idx]
                txt = (page.get_text("text") or "").strip()
                if txt:
                    page_texts.append(txt)
                # Render page for QR detection (and OCR fallback if scanned PDF)
                pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2))
                pil_page = Image.open(io.BytesIO(pix.tobytes("png")))
                qr_values.extend(_decode_qr_from_pil(pil_page))
                if not txt:
                    ocr_txt = _ocr_image_pil(pil_page)
                    if ocr_txt:
                        page_texts.append(ocr_txt)
                        ocr_used = True
                # Also inspect embedded images directly for sharper QR decoding
                for img_info in page.get_images(full=True):
                    try:
                        xref = img_info[0]
                        base_img = doc.extract_image(xref)
                        if base_img and base_img.get("image"):
                            emb_pil = Image.open(io.BytesIO(base_img["image"]))
                            qr_values.extend(_decode_qr_from_pil(emb_pil))
                    except Exception:
                        pass
            doc.close()
            extracted_text = "\n".join(page_texts)
        except Exception:
            pass

    if not extracted_text.strip():
        extracted_text = extract_text_from_file_bytes(content_bytes, filename)

    qr_values = list(dict.fromkeys(qr_values))
    parsed = parse_msme_document(extracted_text)

    # Extract address & registration date more thoroughly
    addr_m = re.search(r"(?:ADDRESS|OFFICIAL\s*ADDRESS|LOCATION|ENTERPRISE\s*LOCATION[^\n]*)\s*[:\-]\s*(.+)", extracted_text, re.IGNORECASE)
    address = addr_m.group(1).strip() if addr_m else parsed.get("state_jurisdiction", "")

    udyam_num = (parsed.get("udyam_number") or "").strip().upper()
    enterprise_name = (parsed.get("legal_name") or "").strip()

    # Hybrid AI Fallback: only invoke Gemini if regex missed required MSME fields
    msme_missing = [f for f, v in [("udyam_number", udyam_num), ("legal_name", enterprise_name)] if not v]
    ai_msme_used = False
    if msme_missing and extracted_text.strip():
        ai_fields = extract_missing_document_fields_with_gemini(extracted_text, "msme_certificate", msme_missing)
        if ai_fields:
            ai_msme_used = True
            if not udyam_num and ai_fields.get("udyam_number"):
                udyam_num = str(ai_fields["udyam_number"]).strip().upper()
            if not enterprise_name and ai_fields.get("legal_name"):
                enterprise_name = str(ai_fields["legal_name"]).strip()
            if ai_fields.get("enterprise_type") and not parsed.get("enterprise_type"):
                parsed["enterprise_type"] = str(ai_fields["enterprise_type"]).upper()
            if ai_fields.get("major_activity") and not parsed.get("major_activity"):
                parsed["major_activity"] = str(ai_fields["major_activity"]).upper()
            if ai_fields.get("date_of_incorporation") and not parsed.get("date_of_incorporation"):
                parsed["date_of_incorporation"] = str(ai_fields["date_of_incorporation"]).strip()

    udyam_format_valid = bool(UDYAM_REGEX.match(udyam_num))

    if qr_values:
        qr_report = _analyze_qr_payload(qr_values[0], udyam_num, enterprise_name)
    else:
        qr_report = {
            "qr_detected": False,
            "qr_content_type": "NONE",
            "qr_payload_preview": "",
            "qr_hostname": "",
            "qr_domain_allowlisted": None,
            "qr_extracted_udyam": "",
            "qr_extracted_name": "",
            "qr_certificate_match": "NO_QR_FOUND",
            "qr_mismatches": [],
        }

    tampering_indicators = list(forensics.get("tampering_indicators", []))
    tampering_indicators.extend(qr_report.get("qr_mismatches", []))
    if parsed.get("status") == "SUSPENDED":
        tampering_indicators.append("Certificate text itself shows SUSPENDED / DEREGISTERED status")

    return {
        "udyam_number": udyam_num,
        "udyam_format_valid": udyam_format_valid,
        "legal_name": enterprise_name,
        "enterprise_type": parsed.get("enterprise_type", "SMALL"),
        "major_activity": parsed.get("major_activity", "MANUFACTURING"),
        "date_of_incorporation": parsed.get("date_of_incorporation", ""),
        "address": address,
        "state_jurisdiction": parsed.get("state_jurisdiction", "India"),
        "status": parsed.get("status", "ACTIVE"),
        "standing": parsed.get("standing", "GOOD_STANDING"),
        "ocr_used": ocr_used,
        "extraction_method": "HYBRID_REGEX_AND_GEMINI_AI" if ai_msme_used else "DETERMINISTIC_REGEX_AND_OCR",
        "document_provided": True,
        "qr_analysis": qr_report,
        "forensics": forensics,
        "tampering_indicators": tampering_indicators,
        "tampering_risk": "HIGH" if (forensics.get("tampering_risk") == "HIGH" or qr_report.get("qr_mismatches")) else forensics.get("tampering_risk", "LOW"),
        "qr_security_note": "A QR code can itself be forged or copied; QR decoding alone does not prove authenticity.",
    }


def _parse_month_key(date_str: str) -> str:
    """Normalizes dates like DD/MM/YYYY, DD-MM-YYYY, or YYYY-MM-DD into YYYY-MM."""
    s = date_str.strip()
    m1 = re.match(r"^(\d{2})[/-](\d{2})[/-](\d{2,4})$", s)
    if m1:
        yr = m1.group(3)
        if len(yr) == 2:
            yr = f"20{yr}"
        return f"{yr}-{m1.group(2)}"
    m2 = re.match(r"^(\d{4})[/-](\d{2})[/-]\d{2}$", s)
    if m2:
        return f"{m2.group(1)}-{m2.group(2)}"
    return "UNKNOWN"


def _parse_statement_period_months(text: str) -> Optional[int]:
    """Detects statement date span like 'FROM 01/11/2026 TO 30/11/2026' -> month count."""
    m = re.search(
        r"FROM\s+(\d{2}[/-]\d{2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2})\s+TO\s+(\d{2}[/-]\d{2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2})",
        text or "",
        re.IGNORECASE,
    )
    if not m:
        return None
    d1 = _parse_flexible_date(m.group(1))
    d2 = _parse_flexible_date(m.group(2))
    if not d1 or not d2 or d2 < d1:
        return None
    months = (d2.year - d1.year) * 12 + (d2.month - d1.month) + 1
    return max(1, months)


def _parse_statement_footer_totals(text: str) -> Dict[str, Optional[float]]:
    """Extracts bank statement TOTAL summary row (Debits, Credits, Closing Balance)."""
    for line in reversed((text or "").splitlines()):
        stripped = line.strip()
        if re.match(r"^(?:GRAND\s*)?TOTAL\b", stripped, re.IGNORECASE):
            amts = [
                parse_currency_amount(a)
                for a in re.findall(r"(?:₹|RS\.?\s*)?([\d,]+\.\d{2})", stripped)
            ]
            if len(amts) >= 3:
                return {"debits": amts[0], "credits": amts[1], "closing_balance": amts[2]}
            if len(amts) == 2:
                return {"debits": amts[0], "credits": amts[1], "closing_balance": None}
    return {"debits": None, "credits": None, "closing_balance": None}


def analyze_bank_statement_pdf(content_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """
    Document-based bank statement analyzer using pdfplumber tables + PyMuPDF/Tesseract OCR
    + Gemini Multimodal Vision fallback + PDF forensics.
    Extracts transactions, monthly credits/debits, average monthly credits, average balance,
    cheque bounces, unusual transactions, non-revenue inflows, and PDF integrity indicators.
    Never claims bank-origin authenticity from PDF extraction alone.
    """
    fn_lower = (filename or "").lower()
    is_image = fn_lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")) or content_bytes.startswith((b"\x89PNG", b"\xff\xd8\xff"))
    is_pdf = fn_lower.endswith(".pdf") or content_bytes.startswith(b"%PDF")
    forensics = inspect_pdf_forensics(content_bytes, filename)
    text_pages: List[str] = []
    structured_transactions: List[Dict[str, Any]] = []
    ocr_used = False

    if is_image:
        try:
            pil_img = Image.open(io.BytesIO(content_bytes))
            ocr_txt = _ocr_image_pil(pil_img)
            if ocr_txt:
                text_pages.append(ocr_txt)
                ocr_used = True
        except Exception:
            pass
    elif is_pdf:
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(content_bytes)) as pdf:
                for page in pdf.pages:
                    ptxt = (page.extract_text() or "").strip()
                    if ptxt:
                        text_pages.append(ptxt)
                    for tbl in page.extract_tables() or []:
                        for row in tbl:
                            if not row:
                                continue
                            cells = [str(c or "").strip() for c in row]
                            row_joined = " | ".join(c for c in cells if c)
                            if len(cells) >= 3 and re.search(r"\b(?:\d{2}[/-]\d{2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2})\b", cells[0]):
                                structured_transactions.append({"raw_cells": cells, "text": row_joined})
        except Exception:
            pass

    full_text = "\n".join(text_pages) if text_pages else extract_text_from_file_bytes(content_bytes, filename)
    date_pat = re.compile(r"\b(\d{2}[/-]\d{2}[/-]\d{2,4}|\d{4}[/-]\d{2}[/-]\d{2})\b")

    # OCR Fallback: when pdfplumber/pypdf yield no readable text or no transaction dates on a scanned PDF
    if is_pdf and (not full_text.strip() or not date_pat.search(full_text)):
        try:
            import fitz

            doc = fitz.open(stream=content_bytes, filetype="pdf")
            ocr_pages: List[str] = []
            for p in doc:
                pix = p.get_pixmap(matrix=fitz.Matrix(2.5, 2.5))
                pil_p = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_t = _ocr_image_pil(pil_p)
                if ocr_t:
                    ocr_pages.append(ocr_t)
            doc.close()
            if ocr_pages:
                full_text = "\n".join(ocr_pages)
                ocr_used = True
        except Exception:
            pass

    base_parsed = parse_bank_document(full_text)
    footer_totals = _parse_statement_footer_totals(full_text)
    explicit_period_months = _parse_statement_period_months(full_text)

    # Extract transaction-level details line by line
    tx_list: List[Dict[str, Any]] = []
    monthly_totals: Dict[str, Dict[str, float]] = {}
    running_balances: List[float] = []
    unusual_transactions: List[Dict[str, Any]] = []
    non_revenue_total = 0.0
    bounce_count = int(base_parsed.get("inward_cheque_bounces", 0) or 0)

    non_rev_kw = ("LOAN", "DISBURSEMENT", "REVERSAL", "SELF TRANSFER", "INTERNAL TRANSFER", "CAPITAL INFUSION", "OD LIMIT", "CC LIMIT", "TERM LOAN", "INTER-ACCOUNT", "DIRECTOR LOAN")
    bounce_kw = ("CHEQUE RETURN", "CHQ RETURN", "ECS RETURN", "NACH RETURN", "INSUFFICIENT FUNDS", "BOUNCE CHARGES")

    for line in full_text.splitlines():
        dm = date_pat.search(line)
        if not dm:
            continue
        date_str = dm.group(1)
        month_key = _parse_month_key(date_str)
        line_u = line.upper()
        if "STATEMENT OF ACCOUNT" in line_u or "STATEMENT DATE" in line_u:
            continue
        line_no_date = date_pat.sub(" ", line_u)
        amt_strs = re.findall(r"(?:₹|RS\.?\s*)?([\d,]+\.\d{2}|\d{1,3}(?:,\d{2,3})+)", line_no_date)
        if not amt_strs:
            continue

        # Heuristic: last amount if >= 2 numbers often represents balance; first is transaction amount
        amounts = [parse_currency_amount(a) for a in amt_strs if parse_currency_amount(a) > 0]
        if not amounts:
            continue

        tx_amt = amounts[0]
        bal_amt = amounts[-1] if len(amounts) >= 2 else None
        if bal_amt is not None:
            running_balances.append(bal_amt)

        is_dr = bool(re.search(r"\b(?:DR|DEBIT|WITHDRAWAL|PAID|EMI|CHARGES)\b|^TO\s+ONL|\bTO\s+(?:ONL|CLG|TRF|CASH)\b|/DR/", line_u)) and not bool(re.search(r"\b(?:CR|CREDIT)\b|/CR/|\bBY\s+(?:ONL|CLG|TRF|CASH)\b", line_u))
        is_cr = bool(re.search(r"\b(?:CR|CREDIT|DEPOSIT|REVERSAL|NEFT|RTGS|IMPS|UPI|DISBURSEMENT)\b|^BY\s+ONL|\bBY\s+(?:ONL|CLG|TRF|CASH)\b|/CR/", line_u)) and not is_dr

        credit_val = tx_amt if is_cr else 0.0
        debit_val = tx_amt if is_dr else 0.0

        desc = re.sub(r"\s+", " ", line.replace(date_str, "")).strip()[:90]
        tx_list.append({
            "date": date_str,
            "description": desc,
            "debit": debit_val,
            "credit": credit_val,
            "balance": bal_amt,
        })

        if month_key != "UNKNOWN":
            bucket = monthly_totals.setdefault(month_key, {"credits": 0.0, "debits": 0.0, "net_cash_flow": 0.0})
            bucket["credits"] = round(bucket["credits"] + credit_val, 2)
            bucket["debits"] = round(bucket["debits"] + debit_val, 2)
            bucket["net_cash_flow"] = round(bucket["credits"] - bucket["debits"], 2)

        if credit_val > 0 and any(k in line_u for k in non_rev_kw):
            non_revenue_total += credit_val
            unusual_transactions.append({"date": date_str, "amount": credit_val, "reason": "Non-revenue / reversal / loan inflow", "description": desc})
        elif tx_amt >= 100000 and tx_amt % 50000 == 0 and any(k in line_u for k in ("CASH", "ROUND", "SUSP", "SELF")):
            unusual_transactions.append({"date": date_str, "amount": tx_amt, "reason": "Large round-figure / cash/self transfer", "description": desc})

        if any(k in line_u for k in bounce_kw):
            unusual_transactions.append({"date": date_str, "amount": tx_amt, "reason": "Cheque / mandate bounce indicator", "description": desc})

    tx_sum_credits = round(sum(t["credit"] for t in tx_list), 2)
    tx_sum_debits = round(sum(t["debit"] for t in tx_list), 2)

    total_credits = float(footer_totals["credits"] or base_parsed.get("verified_bank_total_credits") or 0.0) or tx_sum_credits
    total_debits = float(footer_totals["debits"] or base_parsed.get("verified_bank_total_debits") or 0.0) or tx_sum_debits

    opening_balance: Optional[float] = None
    closing_balance: Optional[float] = footer_totals.get("closing_balance")
    if tx_list and tx_list[0].get("balance") is not None:
        opening_balance = round(tx_list[0]["balance"] + tx_list[0]["debit"] - tx_list[0]["credit"], 2)
    if closing_balance is None and tx_list and tx_list[-1].get("balance") is not None:
        closing_balance = tx_list[-1]["balance"]

    # Multimodal Gemini Vision extraction for scanned/image-only PDFs or when OCR/regex missed key fields
    ai_bank_used = False
    vision_tx_count = 0
    if (is_pdf or is_image) and (not tx_list or (total_credits == 0.0 and total_debits == 0.0) or not base_parsed.get("account_number") or not base_parsed.get("account_holder_name")):
        vision_res = extract_bank_statement_with_gemini_vision(content_bytes, filename)
        if vision_res:
            ai_bank_used = True
            if vision_res.get("bank_name") and base_parsed.get("bank_name") in ("", "Commercial Bank"):
                base_parsed["bank_name"] = str(vision_res["bank_name"]).strip()
            if vision_res.get("account_number") and not base_parsed.get("account_number"):
                base_parsed["account_number"] = str(vision_res["account_number"]).strip().upper()
            if vision_res.get("account_holder_name") and not base_parsed.get("account_holder_name"):
                base_parsed["account_holder_name"] = _clean_entity_name(str(vision_res["account_holder_name"]).strip())
            try:
                v_cred = float(str(vision_res.get("verified_bank_total_credits") or 0).replace(",", ""))
                v_deb = float(str(vision_res.get("verified_bank_total_debits") or 0).replace(",", ""))
                # Prefer exact printed footer TOTAL if OCR parsed it; use Vision when missing or 0
                if not footer_totals["credits"] and (total_credits == 0.0 or not tx_list) and v_cred > 0:
                    total_credits = v_cred
                if not footer_totals["debits"] and (total_debits == 0.0 or not tx_list) and v_deb > 0:
                    total_debits = v_deb
            except Exception:
                pass
            try:
                v_nonrev = float(str(vision_res.get("non_revenue_credits") or 0).replace(",", ""))
                if v_nonrev > non_revenue_total:
                    non_revenue_total = v_nonrev
            except Exception:
                pass
            try:
                if opening_balance is None and vision_res.get("opening_balance") is not None:
                    opening_balance = float(str(vision_res["opening_balance"]).replace(",", ""))
                if closing_balance is None and vision_res.get("closing_balance") is not None:
                    closing_balance = float(str(vision_res["closing_balance"]).replace(",", ""))
                if not base_parsed.get("average_bank_balance") and vision_res.get("average_bank_balance") is not None:
                    base_parsed["average_bank_balance"] = float(str(vision_res["average_bank_balance"]).replace(",", ""))
            except Exception:
                pass
            try:
                v_months = int(vision_res.get("months_covered") or 0)
                if v_months > 0 and explicit_period_months is None:
                    explicit_period_months = v_months
            except Exception:
                pass
            try:
                vision_tx_count = int(vision_res.get("transactions_extracted_count") or 0)
                v_bounces = int(vision_res.get("inward_cheque_bounces") or 0)
                if v_bounces > bounce_count:
                    bounce_count = v_bounces
            except Exception:
                pass

    # Secondary text-based Gemini fallback for non-PDF text files with missing fields
    bank_missing = []
    if not base_parsed.get("account_number"):
        bank_missing.append("account_number")
    if not base_parsed.get("account_holder_name"):
        bank_missing.append("account_holder_name")
    if total_credits == 0.0 and total_debits == 0.0:
        bank_missing.append("verified_bank_total_credits")
    if bank_missing and full_text.strip() and not ai_bank_used:
        ai_bf = extract_missing_document_fields_with_gemini(full_text, "bank_statement", bank_missing)
        if ai_bf:
            ai_bank_used = True
            if not base_parsed.get("account_number") and ai_bf.get("account_number"):
                base_parsed["account_number"] = str(ai_bf["account_number"]).strip().upper()
            if not base_parsed.get("account_holder_name") and ai_bf.get("account_holder_name"):
                base_parsed["account_holder_name"] = _clean_entity_name(str(ai_bf["account_holder_name"]).strip())
            if not base_parsed.get("bank_name") and ai_bf.get("bank_name"):
                base_parsed["bank_name"] = str(ai_bf["bank_name"]).strip()
            if total_credits == 0.0 and ai_bf.get("verified_bank_total_credits"):
                try:
                    total_credits = float(str(ai_bf["verified_bank_total_credits"]).replace(",", ""))
                except Exception:
                    pass
            if total_debits == 0.0 and ai_bf.get("verified_bank_total_debits"):
                try:
                    total_debits = float(str(ai_bf["verified_bank_total_debits"]).replace(",", ""))
                except Exception:
                    pass

    non_revenue_credits = round(max(float(base_parsed.get("non_revenue_credits") or 0.0), non_revenue_total), 2)
    if total_credits > 0:
        non_revenue_credits = min(non_revenue_credits, total_credits)

    month_count = explicit_period_months or (len(monthly_totals) if monthly_totals else 1)
    avg_monthly_credits = round(total_credits / month_count, 2) if total_credits > 0 else 0.0

    avg_balance = float(base_parsed.get("average_bank_balance") or 0.0)
    if opening_balance is not None and closing_balance is not None and (avg_balance == 0.0 or avg_balance == closing_balance):
        avg_balance = round((opening_balance + closing_balance) / 2.0, 2)
    elif avg_balance == 0.0 and running_balances:
        avg_balance = round(sum(running_balances) / len(running_balances), 2)
    elif avg_balance == 0.0 and closing_balance is not None:
        avg_balance = round(closing_balance, 2)

    tx_count = max(len(tx_list), len(structured_transactions), vision_tx_count)
    net_cash_flow = round(total_credits - total_debits, 2)

    # Guard against false POSITIVE on unreadable / empty statements
    if total_credits == 0.0 and total_debits == 0.0 and tx_count == 0:
        operating_cash_flow = "UNAVAILABLE"
        cpa_opinion = "UNVERIFIED_STATEMENT_UNREADABLE"
    elif net_cash_flow < 0 or bounce_count >= 3:
        operating_cash_flow = "NEGATIVE"
        cpa_opinion = "ADVERSE_DISCREPANCY_DETECTED"
    else:
        cf_base = base_parsed.get("operating_cash_flow", "POSITIVE")
        operating_cash_flow = "POSITIVE" if cf_base in ("UNAVAILABLE", "") and total_credits > 0 else cf_base
        cpa_opinion = "ADVERSE_DISCREPANCY_DETECTED" if operating_cash_flow == "NEGATIVE" else base_parsed.get("cpa_opinion", "UNQUALIFIED_CLEAN")

    # Check numeric/formatting anomalies (e.g., summary vs row sum mismatch, unreadable PDF)
    doc_indicators = list(forensics.get("tampering_indicators", []))
    visual_tamper_flagged = False
    if total_credits > 0 and tx_sum_credits > 0 and not ocr_used and abs(total_credits - tx_sum_credits) > max(1000.0, total_credits * 0.2):
        doc_indicators.append(
            f"Summary total credits (₹{int(total_credits):,}) differ significantly from summed transaction rows (₹{int(tx_sum_credits):,})"
        )
    if not base_parsed.get("account_number"):
        doc_indicators.append("Bank account number missing or unreadable in statement PDF")
    if total_credits == 0.0 and total_debits == 0.0 and tx_count == 0:
        doc_indicators.append("No credits or transaction rows could be extracted from uploaded statement")

    # Corporate vs Savings (SB-) account type contradiction check
    acc_str = base_parsed.get("account_number") or "NOT_PROVIDED"
    holder_upper = (base_parsed.get("account_holder_name") or "").upper()
    corp_markers = ("PRIVATE LIMITED", "PVT LTD", "PVT. LTD", "LLP", "LIMITED", "CORP")
    if acc_str.upper().startswith("SB-") and any(cm in holder_upper for cm in corp_markers):
        doc_indicators.append(
            f"Entity-Account mismatch: Savings Bank account ({acc_str}) claimed under corporate entity '{base_parsed.get('account_holder_name')}'"
        )
        visual_tamper_flagged = True

    # OpenCV header-vs-body sharpness differential check for flattened edited scanned statements
    if is_pdf and (ocr_used or forensics.get("embedded_image_count", 0) > 0):
        try:
            import cv2
            import fitz

            doc_cv = fitz.open(stream=content_bytes, filetype="pdf")
            if doc_cv.page_count > 0:
                pix0 = doc_cv[0].get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
                arr = np.array(Image.open(io.BytesIO(pix0.tobytes("png"))).convert("L"))
                h_img, _w_img = arr.shape
                hdr_band = arr[int(h_img * 0.12):int(h_img * 0.34), :]
                body_band = arr[int(h_img * 0.40):int(h_img * 0.85), :]
                if hdr_band.size > 0 and body_band.size > 0:
                    hdr_lap = float(cv2.Laplacian(hdr_band, cv2.CV_64F).var())
                    body_lap = float(cv2.Laplacian(body_band, cv2.CV_64F).var())
                    # Flag only extreme sharpness disparity (sharp crisp overlay pasted onto softer scanned body)
                    if body_lap > 15.0 and hdr_lap > body_lap * 2.8:
                        doc_indicators.append(
                            f"Visual sharpness disparity between Customer Details header and scanned transaction body (laplacian {hdr_lap:.0f} vs {body_lap:.0f})"
                        )
                        visual_tamper_flagged = True
            doc_cv.close()
        except Exception:
            pass

    # Gemini Vision visual tampering audit for scanned/image-based statements
    if (is_pdf or is_image) and (ocr_used or is_image or forensics.get("embedded_image_count", 0) > 0):
        v_tamper = inspect_bank_statement_visual_tampering_with_gemini(content_bytes, filename)
        if v_tamper.get("tampered_suspected"):
            visual_tamper_flagged = True
            for anom in v_tamper.get("visual_anomalies", []):
                msg = f"Visual Forensics: {anom}"
                if msg not in doc_indicators:
                    doc_indicators.append(msg)

    tampering_suspected = bool(
        visual_tamper_flagged
        or forensics.get("tampering_risk") == "HIGH"
        or len(forensics.get("tampering_indicators", [])) >= 1
    )
    tampering_risk = (
        "HIGH"
        if (visual_tamper_flagged or forensics.get("tampering_risk") == "HIGH" or len(doc_indicators) >= 2)
        else ("MEDIUM" if doc_indicators else "LOW")
    )

    masked_acc = "NOT_PROVIDED" if acc_str == "NOT_PROVIDED" else (f"XXXX-{acc_str.split('-')[-1]}" if "-" in acc_str else f"XXXX-{acc_str[-4:]}")

    ext_method = (
        "HYBRID_OCR_AND_GEMINI_VISION"
        if (ai_bank_used and (ocr_used or not text_pages))
        else ("HYBRID_REGEX_AND_GEMINI_AI" if ai_bank_used else ("TESSERACT_OCR_AND_REGEX" if ocr_used else "DETERMINISTIC_REGEX_AND_PDFPLUMBER"))
    )

    return {
        "bank_name": base_parsed.get("bank_name", "Commercial Bank"),
        "account_number": acc_str,
        "account_number_masked": masked_acc,
        "account_holder_name": base_parsed.get("account_holder_name", ""),
        "extraction_method": ext_method,
        "ocr_used": ocr_used,
        "statement_months": month_count,
        "opening_balance": opening_balance,
        "closing_balance": closing_balance,
        "net_cash_flow": net_cash_flow,
        "verified_bank_total_credits": round(total_credits, 2),
        "verified_bank_total_debits": round(total_debits, 2),
        "non_revenue_credits": non_revenue_credits,
        "average_monthly_credits": avg_monthly_credits,
        "monthly_cash_flow": monthly_totals,
        "average_bank_balance": round(avg_balance, 2),
        "inward_cheque_bounces": bounce_count,
        "operating_cash_flow": operating_cash_flow,
        "cpa_opinion": cpa_opinion,
        "transactions_extracted_count": tx_count,
        "unusual_transactions": unusual_transactions[:10],
        "forensics": forensics,
        "tampering_suspected": tampering_suspected,
        "tampering_risk": tampering_risk,
        "document_integrity_indicators": doc_indicators,
        "document_provided": True,
        "bank_origin_authenticated": False,
        "authenticity_disclaimer": "Document-based PDF extraction only; cannot prove bank-origin authenticity without Account Aggregator / live bank feed.",
    }


def _parse_flexible_date(raw_str: str) -> Optional[date]:
    """Parses common Indian & ISO date strings into a date object."""
    s = (raw_str or "").strip()
    if not s:
        return None
    # Remove ordinal suffixes like 12th, 1st
    s = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)
    # Trim trailing parenthetical remarks
    s = re.split(r"\s*[\(\[]", s)[0].strip()

    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%d-%m-%y",
        "%d/%m/%y",
        "%d %b %Y",
        "%d %B %Y",
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%b %d, %Y",
        "%B %d, %Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass

    # Fallback: extract first date token inside string
    m_iso = re.search(r"\b(\d{4}[/-]\d{2}[/-]\d{2})\b", s)
    if m_iso:
        return _parse_flexible_date(m_iso.group(1))
    m_dmy = re.search(r"\b(\d{2}[/-]\d{2}[/-]\d{2,4})\b", s)
    if m_dmy:
        return _parse_flexible_date(m_dmy.group(1))
    return None


def validate_4_day_confirmation_window(
    issue_date_str: str = "",
    valid_until_str: str = "",
    reference_today: Optional[date] = None,
) -> Dict[str, Any]:
    """
    Enforces the strict 4-day validity rule for Bank Confirmation Letters:
    - Letter must have a Valid Until / Expiry date (or explicit 'valid for next 4 days' from Issue Date).
    - Valid Until must be >= today AND <= today + 4 days.
    - If Issue Date is provided, Issue Date <= today and (Valid Until - Issue Date) <= 4 days.
    """
    today = reference_today or datetime.now().date()
    issue_dt = _parse_flexible_date(issue_date_str)
    valid_dt = _parse_flexible_date(valid_until_str)

    if not valid_dt and issue_dt:
        # Check if explicit relative 4-day phrase existed (handled by caller setting valid_until_str, else missing)
        pass

    if not valid_dt:
        return {
            "date_valid_4_days": False,
            "status": "MANUAL_REVIEW",
            "issue_date": issue_dt.isoformat() if issue_dt else issue_date_str,
            "valid_until": valid_until_str,
            "days_remaining": None,
            "reason": "Missing or unreadable 'Valid Until / Expiry Date' on confirmation letter. Cannot verify 4-day validity window.",
        }

    if issue_dt and issue_dt > today:
        return {
            "date_valid_4_days": False,
            "status": "FAILED",
            "issue_date": issue_dt.isoformat(),
            "valid_until": valid_dt.isoformat(),
            "days_remaining": (valid_dt - today).days,
            "reason": f"Confirmation letter issue date ({issue_dt.isoformat()}) is in the future (post-dated).",
        }

    days_remaining = (valid_dt - today).days
    span_days = (valid_dt - issue_dt).days if issue_dt else days_remaining

    if days_remaining < 0:
        return {
            "date_valid_4_days": False,
            "status": "FAILED",
            "issue_date": issue_dt.isoformat() if issue_dt else "",
            "valid_until": valid_dt.isoformat(),
            "days_remaining": days_remaining,
            "reason": f"Confirmation letter expired {abs(days_remaining)} day(s) ago (Valid Until: {valid_dt.isoformat()}).",
        }

    if days_remaining > 4 or (issue_dt and span_days > 4):
        return {
            "date_valid_4_days": False,
            "status": "FAILED",
            "issue_date": issue_dt.isoformat() if issue_dt else "",
            "valid_until": valid_dt.isoformat(),
            "days_remaining": days_remaining,
            "reason": (
                f"Validity window ({span_days if issue_dt else days_remaining} days; Valid Until: {valid_dt.isoformat()}) "
                f"exceeds the strict 4-day limit required to confirm the letter is freshly issued and legitimate."
            ),
        }

    return {
        "date_valid_4_days": True,
        "status": "DOCUMENT_CHECKED",
        "issue_date": issue_dt.isoformat() if issue_dt else "",
        "valid_until": valid_dt.isoformat(),
        "days_remaining": days_remaining,
        "reason": f"Legit 4-day window verified: valid for next {days_remaining} day(s) until {valid_dt.isoformat()}.",
    }


def analyze_govt_confirmation_letter(content_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """
    Analyzes Portal 4: Bank Confirmation Letter (PDF, Image with OCR/QR, or TXT).
    Extracts issuing bank/authority, holder/business name, bank account number, and issue/valid-until dates,
    validates the strict 4-day expiry window, and runs PDF forensic checks.
    """
    fn_lower = (filename or "").lower()
    is_image = fn_lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")) or content_bytes.startswith((b"\x89PNG", b"\xff\xd8\xff"))
    is_pdf = fn_lower.endswith(".pdf") or content_bytes.startswith(b"%PDF")

    forensics = inspect_pdf_forensics(content_bytes, filename)
    qr_values: List[str] = []
    extracted_text = ""

    if is_image:
        try:
            pil_img = Image.open(io.BytesIO(content_bytes))
            qr_values = _decode_qr_from_pil(pil_img)
            extracted_text = _ocr_image_pil(pil_img)
        except Exception:
            pass
    elif is_pdf:
        try:
            import fitz

            doc = fitz.open(stream=content_bytes, filetype="pdf")
            parts = []
            for p in doc:
                txt = (p.get_text("text") or "").strip()
                if txt:
                    parts.append(txt)
                pix = p.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
                pil_p = Image.open(io.BytesIO(pix.tobytes("png")))
                qr_values.extend(_decode_qr_from_pil(pil_p))
                if not txt:
                    ocr_t = _ocr_image_pil(pil_p)
                    if ocr_t:
                        parts.append(ocr_t)
            doc.close()
            extracted_text = "\n".join(parts)
        except Exception:
            pass

    if not extracted_text.strip():
        extracted_text = extract_text_from_file_bytes(content_bytes, filename)

    authority = _extract_labeled_value(
        extracted_text,
        [
            r"ISSUING\s*BANK",
            r"ISSUING\s*AUTHORITY",
            r"ISSUING\s*INSTITUTION",
            r"BRANCH(?:\s*NAME)?",
            r"ISSUED\s*BY",
            r"DEPARTMENT",
        ],
    )
    holder_name = _clean_entity_name(
        _extract_labeled_value(
            extracted_text,
            [
                r"ACCOUNT\s*HOLDER(?:\s*NAME)?",
                r"BUSINESS\s*NAME",
                r"APPLICANT\s*NAME",
                r"ENTERPRISE\s*NAME",
                r"COMPANY\s*NAME",
                r"BENEFICIARY\s*NAME",
            ],
        )
    )
    bank_name = _extract_labeled_value(extracted_text, [r"BANK\s*NAME", r"BANK\s*INSTITUTION"]) or ""
    if not bank_name:
        for known in ["HDFC Bank", "ICICI Bank", "State Bank of India", "SBI", "Axis Bank", "Kotak Mahindra Bank", "Bank of Baroda", "Punjab National Bank", "PNB"]:
            if known.lower() in extracted_text.lower():
                bank_name = known
                break

    acc_match = re.search(r"\b([A-Z]{3,5}-[0-9]{6,16})\b", extracted_text)
    if acc_match:
        bank_account = acc_match.group(1).strip().upper()
    else:
        acc_val = _extract_labeled_value(extracted_text, [r"BANK\s*ACCOUNT(?:\s*NO|\s*NUMBER)?", r"ACCOUNT\s*NUMBER", r"ACCOUNT\s*NO", r"A/C\s*NO"])
        if acc_val:
            m_num = re.search(r"([A-Z]{2,6}-?\d{6,16}|\d{8,18})", acc_val, re.IGNORECASE)
            bank_account = m_num.group(1).upper() if m_num else acc_val.split()[0].upper()
        else:
            bank_account = ""

    issue_raw = (
        _extract_labeled_value(extracted_text, [r"ISSUE\s*DATE", r"DATE\s*OF\s*ISSUE", r"LETTER\s*DATE", r"DATED", r"DATE"])
        or ""
    )
    valid_raw = (
        _extract_labeled_value(
            extracted_text,
            [r"VALID\s*UNTIL", r"VALID\s*TILL", r"VALID\s*UPTO", r"EXPIRY\s*DATE", r"EXPIRES\s*ON", r"VALIDITY\s*DATE"],
        )
        or ""
    )

    # Support explicit text phrase like "VALID FOR NEXT 4 DAYS" when issue date exists
    if not valid_raw and issue_raw:
        m_rel = re.search(r"VALID\s*(?:FOR\s*NEXT|FOR)?\s*(\d+)\s*DAY", extracted_text, re.IGNORECASE)
        issue_dt = _parse_flexible_date(issue_raw)
        if m_rel and issue_dt:
            valid_raw = (issue_dt + timedelta(days=int(m_rel.group(1)))).isoformat()

    # Hybrid AI Fallback: only invoke Gemini if regex missed required confirmation letter fields
    conf_missing = [
        f for f, v in [
            ("bank_account_number", bank_account),
            ("account_holder_name", holder_name),
            ("issue_date", issue_raw),
            ("valid_until", valid_raw),
        ] if not v
    ]
    ai_conf_used = False
    if conf_missing and extracted_text.strip():
        ai_cf = extract_missing_document_fields_with_gemini(extracted_text, "bank_confirmation_letter", conf_missing)
        if ai_cf:
            ai_conf_used = True
            if not authority and ai_cf.get("authority"):
                authority = str(ai_cf["authority"]).strip()
            if not holder_name and ai_cf.get("account_holder_name"):
                holder_name = _clean_entity_name(str(ai_cf["account_holder_name"]).strip())
            if not bank_name and ai_cf.get("bank_name"):
                bank_name = str(ai_cf["bank_name"]).strip()
            if not bank_account and ai_cf.get("bank_account_number"):
                bank_account = str(ai_cf["bank_account_number"]).strip().upper()
            if not issue_raw and ai_cf.get("issue_date"):
                issue_raw = str(ai_cf["issue_date"]).strip()
            if not valid_raw and ai_cf.get("valid_until"):
                valid_raw = str(ai_cf["valid_until"]).strip()

    win = validate_4_day_confirmation_window(issue_raw, valid_raw)
    masked_acc = "NOT_PROVIDED" if not bank_account else (f"XXXX-{bank_account.split('-')[-1]}" if "-" in bank_account else f"XXXX-{bank_account[-4:]}")

    qr_values = list(dict.fromkeys(qr_values))
    tampering_indicators = list(forensics.get("tampering_indicators", []))

    ver_status = win["status"]
    if tampering_indicators and ver_status == "DOCUMENT_CHECKED":
        ver_status = "MANUAL_REVIEW"

    return {
        "document_provided": True,
        "authority": authority or bank_name or "Issuing Bank Confirmation Desk",
        "account_holder_name": holder_name,
        "bank_name": bank_name or "Commercial Bank",
        "bank_account_number": bank_account,
        "bank_account_masked": masked_acc,
        "issue_date": win["issue_date"],
        "valid_until": win["valid_until"],
        "days_remaining": win["days_remaining"],
        "date_valid_4_days": win["date_valid_4_days"],
        "validity_reason": win["reason"],
        "qr_detected": bool(qr_values),
        "forensics": forensics,
        "tampering_indicators": tampering_indicators,
        "verification_status": ver_status,
        "extraction_method": "HYBRID_REGEX_AND_GEMINI_AI" if ai_conf_used else "DETERMINISTIC_REGEX_AND_OCR",
        "verification_method": "Bank Confirmation Letter + Strict 4-Day Date & Account Check",
        "verification_source": "BANK_CONFIRMATION_LETTER_CHECK",
    }
