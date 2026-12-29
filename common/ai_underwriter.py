"""
Google Gemini AI Underwriting Analyst & Hybrid Document Extraction Engine.
Combines real generative AI reasoning (google-genai) with strict deterministic
security guardrails:
1. Semantic embeddings for Qdrant underwriting policy retrieval.
2. Fallback structured JSON extraction for messy/unstructured PDF & OCR text
   (all extracted fields remain subject to strict regex/date/account validation).
3. Multimodal PDF/image visual tampering inspection for bank statements.
4. LangGraph AI Underwriting Analyst node providing semantic identity comparison,
   financial coherence reasoning, subtle risk signal detection, and an executive
   credit memo — conservatively bounded so AI can never override hard rejections
   or waive required human review when live institutional APIs are unavailable.
"""

import asyncio
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

_EMBED_CACHE: Dict[str, List[float]] = {}

_GEMINI_PLACEHOLDERS = {
    "your_gemini_api_key",
    "your_api_key",
    "changeme",
    "none",
    "null",
}

_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
)

_RETRYABLE_ERRORS = (
    "NOT_FOUND",
    "404",
    "503",
    "500",
    "504",
    "429",
    "ServerError",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "RESOURCE_EXHAUSTED",
    "JSONDecodeError",
    "ValueError",
    "Timeout",
)


def get_gemini_api_key() -> str:
    load_dotenv(override=True)
    key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if key.lower() in _GEMINI_PLACEHOLDERS:
        return ""
    return key


def get_gemini_model() -> str:
    load_dotenv(override=True)
    return (
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip().strip('"').strip("'")
        or "gemini-3.5-flash-lite"
    )


def get_gemini_embed_model() -> str:
    load_dotenv(override=True)
    return (
        os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip().strip('"').strip("'")
        or "gemini-embedding-001"
    )


def is_gemini_configured() -> bool:
    return bool(get_gemini_api_key())


def get_gemini_status() -> Dict[str, Any]:
    key = get_gemini_api_key()
    masked = ""
    if key:
        masked = ("*" * len(key)) if len(key) <= 8 else f"{key[:4]}...{key[-4:]}"
    return {
        "ai_provider": "Google Gemini" if key else "Deterministic Rules (Gemini Key Not Set)",
        "ai_configured": bool(key),
        "ai_model": get_gemini_model(),
        "ai_embed_model": get_gemini_embed_model(),
        "gemini_key_masked": masked,
    }


def _get_client(timeout_ms: int = 12_000):
    key = get_gemini_api_key()
    if not key:
        return None
    from google import genai
    from google.genai import types
    # Gemini REST API rejects manual server deadlines below 10s with 400 INVALID_ARGUMENT.
    safe_timeout_ms = max(10_000, int(timeout_ms))
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=safe_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _strip_json_fences(raw_text: str) -> str:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        txt = txt[start:end + 1]
    return txt.strip()


def _detect_media_mime(content_bytes: bytes, filename: str = "") -> str:
    fn_lower = (filename or "").lower()
    if fn_lower.endswith(".png") or content_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if fn_lower.endswith((".jpg", ".jpeg")) or content_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if fn_lower.endswith(".webp"):
        return "image/webp"
    return "application/pdf"


def _generate_json_with_fallback(
    client: Any,
    contents: Any,
    temperature: float = 0.0,
    max_output_tokens: int = 1200,
) -> Tuple[Optional[Dict[str, Any]], str, Optional[Exception]]:
    """
    Calls Gemini in strict JSON mode across verified fast models, switching cleanly
    on deprecated models (404), transient load errors (503/504/429), or truncated JSON.
    """
    from google.genai import types

    candidates = list(dict.fromkeys([get_gemini_model(), *_FALLBACK_MODELS]))
    last_err: Optional[Exception] = None
    for model_id in candidates:
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    response_mime_type="application/json",
                ),
            )
            parsed = json.loads(_strip_json_fences(getattr(resp, "text", "") or "{}"))
            if not isinstance(parsed, dict):
                raise ValueError("Non-object JSON response from Gemini")
            return parsed, model_id, None
        except Exception as exc:
            last_err = exc
            err_s = f"{type(exc).__name__} {exc}"
            if any(tok in err_s for tok in _RETRYABLE_ERRORS):
                continue
            return None, model_id, exc
    return None, candidates[0], last_err


def embed_text_gemini(text: str) -> Optional[List[float]]:
    """
    Computes a semantic embedding vector via Google Gemini Embeddings API.
    Returns None cleanly if GEMINI_API_KEY is unset or the call fails so callers
    can fall back to deterministic local embeddings.
    """
    cache_key = text[:512]
    if cache_key in _EMBED_CACHE:
        return _EMBED_CACHE[cache_key]

    client = _get_client(timeout_ms=10_000)
    if not client:
        return None

    try:
        resp = client.models.embed_content(
            model=get_gemini_embed_model(),
            contents=text[:4000],
        )
        embeddings = getattr(resp, "embeddings", None) or []
        if embeddings and getattr(embeddings[0], "values", None):
            vec = [float(x) for x in embeddings[0].values]
            _EMBED_CACHE[cache_key] = vec
            return vec
    except Exception:
        return None
    return None


def embed_texts_gemini_batch(texts: List[str]) -> Optional[List[List[float]]]:
    """Batch-embeds multiple policy strings in one Gemini API round-trip."""
    if not texts:
        return []
    client = _get_client(timeout_ms=10_000)
    if not client:
        return None
    try:
        resp = client.models.embed_content(
            model=get_gemini_embed_model(),
            contents=[t[:4000] for t in texts],
        )
        embeddings = getattr(resp, "embeddings", None) or []
        if len(embeddings) == len(texts) and all(getattr(e, "values", None) for e in embeddings):
            vecs = [[float(x) for x in e.values] for e in embeddings]
            for t, v in zip(texts, vecs):
                _EMBED_CACHE[t[:512]] = v
            return vecs
    except Exception:
        return None
    return None


def extract_missing_document_fields_with_gemini(
    raw_text: str,
    doc_kind: str,
    missing_fields: List[str],
) -> Dict[str, Any]:
    """
    Uses Gemini structured JSON mode as a hybrid fallback when regex parsers miss
    fields in messy/unstructured OCR or PDF text. Never invents data (null if absent).
    """
    if not raw_text or not raw_text.strip() or not missing_fields:
        return {}
    client = _get_client()
    if not client:
        return {}

    schema_hints = {
        "msme_certificate": {
            "udyam_number": "string matching UDYAM-XX-00-0000000 or null",
            "legal_name": "enterprise/business legal name or null",
            "enterprise_type": "MICRO, SMALL, MEDIUM, or null",
            "major_activity": "MANUFACTURING, SERVICES, TRADING, or null",
            "date_of_incorporation": "date string or null",
        },
        "bank_statement": {
            "bank_name": "bank institution name or null",
            "account_number": "bank account number string or null",
            "account_holder_name": "account holder legal name or null",
            "verified_bank_total_credits": "numeric total credits/deposits in INR or null",
            "verified_bank_total_debits": "numeric total debits/withdrawals in INR or null",
            "inward_cheque_bounces": "integer count or null",
            "operating_cash_flow": "POSITIVE or NEGATIVE or null",
        },
        "bank_confirmation_letter": {
            "authority": "issuing bank or branch name or null",
            "account_holder_name": "account holder / business name or null",
            "bank_name": "bank name or null",
            "bank_account_number": "account number confirmed in letter or null",
            "issue_date": "YYYY-MM-DD issue date or null",
            "valid_until": "YYYY-MM-DD expiry/valid-until date (or compute from 'valid for next N days' if issue_date is explicit) or null",
        },
    }

    prompt = (
        f"You are extracting structured verification fields from an Indian commercial loan document ({doc_kind}).\n"
        f"Regex extraction missed these fields: {', '.join(missing_fields)}.\n"
        f"Extract ONLY values explicitly present in the document text below. If a field is not stated, return null. Never fabricate numbers or dates.\n"
        f"Return strict JSON matching this shape: {json.dumps(schema_hints.get(doc_kind, {}))}\n\n"
        f"DOCUMENT TEXT:\n{raw_text[:8000]}"
    )

    parsed, _model, _err = _generate_json_with_fallback(client, prompt, temperature=0.0, max_output_tokens=900)
    if parsed:
        return {k: v for k, v in parsed.items() if v is not None and str(v).strip() != ""}
    return {}


def inspect_bank_statement_visual_tampering_with_gemini(
    content_bytes: bytes,
    filename: str = "",
) -> Dict[str, Any]:
    """
    Uses Gemini Multimodal Vision to visually inspect scanned/image-based bank
    statements for document tampering: pasted/overlaid Customer Details, font/weight
    or sharpness mismatches, white-out cover boxes, baseline misalignment, branch vs
    customer address contradictions, or Savings (SB) account on a Pvt Ltd company.
    """
    if not content_bytes:
        return {}
    client = _get_client(timeout_ms=15_000)
    if not client:
        return {}

    from google.genai import types

    mime_type = _detect_media_mime(content_bytes, filename)
    prompt = (
        "You are a Forensic Bank Document Examiner auditing this bank statement PDF/image for forgery or visual tampering.\n"
        "Inspect the visual layout carefully — DO NOT assume it is genuine just because totals add up.\n"
        "Check specifically for:\n"
        "1. Edited / pasted CUSTOMER DETAILS, Account Holder Name, Account No, Balances, or Totals: font family/weight differences, darker/sharper overlaid digital text vs blurrier scanned surroundings, misaligned colons/baselines, extra trailing punctuation (like 'LIMITED .'), or white-out boxes covering original text.\n"
        "2. Structural contradictions: e.g., a Savings Account ('SB-' / Savings) belonging to a Private Limited / LLP / Limited company, OR issuing branch city/state contradicting the customer address, OR tiny retail personal UPI transfers (Rs 25-200) inside a claimed corporate Pvt Ltd statement.\n"
        "Do NOT flag normal synthetic/uniform clean PDFs as tampered if fonts, alignment, and text sharpness are consistent across the whole page and there are no contradictions.\n"
        "Return strict JSON:\n"
        "{\n"
        '  "tampered_suspected": true or false,\n'
        '  "tampering_severity": "HIGH" or "MEDIUM" or "NONE",\n'
        '  "visual_anomalies": ["specific observable anomaly 1", "..."]\n'
        "}"
    )

    part = types.Part.from_bytes(data=content_bytes, mime_type=mime_type)
    parsed, _model, _err = _generate_json_with_fallback(client, [part, prompt], temperature=0.0, max_output_tokens=700)
    if parsed:
        anomalies = [str(a).strip() for a in (parsed.get("visual_anomalies") or []) if str(a).strip()]
        return {
            "tampered_suspected": bool(parsed.get("tampered_suspected", False)) and bool(anomalies),
            "tampering_severity": str(parsed.get("tampering_severity") or ("HIGH" if anomalies else "NONE")).upper(),
            "visual_anomalies": anomalies[:6],
        }
    return {}


def extract_bank_statement_with_gemini_vision(
    content_bytes: bytes,
    filename: str = "",
) -> Dict[str, Any]:
    """
    Multimodal Gemini Vision extraction for scanned / image-only bank statement PDFs
    where pdfplumber/pypdf return empty text. Returns structured statement totals,
    opening/closing/average balances, period months, bounces, and non-revenue reversals.
    """
    if not content_bytes:
        return {}
    client = _get_client(timeout_ms=15_000)
    if not client:
        return {}

    from google.genai import types

    mime_type = _detect_media_mime(content_bytes, filename)
    prompt = (
        "You are an expert Indian commercial bank statement auditor.\n"
        "Carefully read ALL pages and table rows of this bank statement document.\n"
        "Extract exact figures directly visible in the statement. Never invent or guess numbers.\n"
        "Rules:\n"
        "- Sum every Credit entry (or read the statement TOTAL row Credit column) for `verified_bank_total_credits`.\n"
        "- Sum every Debit entry (or read the statement TOTAL row Debit column) for `verified_bank_total_debits`.\n"
        "- Extract `opening_balance` (from statement header or derived from Row 1 balance + debit - credit) and `closing_balance` (final row / TOTAL row balance).\n"
        "- Compute `average_bank_balance`: if explicitly printed use it, otherwise compute (opening_balance + closing_balance) / 2 rounded to 2 decimals.\n"
        "- Extract `months_covered` as integer from the statement period (e.g. 01/11/2026 to 30/11/2026 -> 1).\n"
        "- Sum any reversals, loan disbursements, or internal transfers into `non_revenue_credits`.\n"
        "- Count all transaction rows (`transactions_extracted_count`), credit entries (`credit_entries_count`), and cheque/ECS/NACH return bounces (`inward_cheque_bounces`).\n"
        "Return strict JSON:\n"
        "{\n"
        '  "bank_name": "string or null",\n'
        '  "account_number": "string or null",\n'
        '  "account_holder_name": "string or null",\n'
        '  "statement_period_start": "YYYY-MM-DD or string or null",\n'
        '  "statement_period_end": "YYYY-MM-DD or string or null",\n'
        '  "months_covered": 1,\n'
        '  "opening_balance": 0.0,\n'
        '  "closing_balance": 0.0,\n'
        '  "average_bank_balance": 0.0,\n'
        '  "verified_bank_total_credits": 0.0,\n'
        '  "verified_bank_total_debits": 0.0,\n'
        '  "non_revenue_credits": 0.0,\n'
        '  "transactions_extracted_count": 0,\n'
        '  "credit_entries_count": 0,\n'
        '  "inward_cheque_bounces": 0\n'
        "}"
    )

    part = types.Part.from_bytes(data=content_bytes, mime_type=mime_type)
    parsed, _model, _err = _generate_json_with_fallback(client, [part, prompt], temperature=0.0, max_output_tokens=1100)
    if parsed:
        return {k: v for k, v in parsed.items() if v is not None and str(v).strip() != ""}
    return {}


def _run_gemini_underwriting_sync(payload: Dict[str, Any]) -> Dict[str, Any]:
    model_name = get_gemini_model()
    client = _get_client()
    if not client:
        return {
            "ai_status": "UNAVAILABLE",
            "ai_provider": "Google Gemini",
            "model_name": model_name,
            "semantic_identity_assessment": {
                "same_legal_entity": None,
                "reasoning": "GEMINI_API_KEY is not configured in .env or API Settings; deterministic rule engine ran alone.",
            },
            "financial_coherence_assessment": {
                "coherent": None,
                "reasoning": "Awaiting GEMINI_API_KEY for narrative financial reasoning.",
            },
            "subtle_risk_signals": [],
            "recommended_officer_actions": [],
            "ai_risk_delta": 0.0,
            "executive_credit_memo": "Gemini AI Analyst unavailable (GEMINI_API_KEY not configured). Verification relied strictly on deterministic cross-agent rules.",
        }

    prompt = (
        "You are a Senior Commercial Loan Underwriting AI Analyst inside a multi-agent A2A verification network.\n"
        "Review the verified evidence below from 4 independent sources (Consent/GSTIN Port 8001, MSME Udyam Port 8002, Banking PDF Port 8003, and 4-Day Bank Confirmation Letter Portal 4) plus deterministic policy checks.\n"
        "STRICT RULES:\n"
        "- Never invent figures, transactions, or registration numbers not shown in the input.\n"
        "- Note any subtle semantic discrepancies (e.g., entity naming variations, suspiciously high non-revenue inflows, borderline 4-day confirmation issues, tampering metadata, missing live API coverage).\n"
        "- Return `ai_risk_delta` between 0 and 15 (0 if consistent with rule findings, higher if you spot additional subtle risk).\n"
        "- Respond ONLY in strict JSON with keys:\n"
        "  {\n"
        '    "semantic_identity_assessment": {"same_legal_entity": true/false/null, "reasoning": "..."},\n'
        '    "financial_coherence_assessment": {"coherent": true/false/null, "reasoning": "..."},\n'
        '    "subtle_risk_signals": ["..."],\n'
        '    "recommended_officer_actions": ["..."],\n'
        '    "ai_risk_delta": 0,\n'
        '    "executive_credit_memo": "2-3 concise sentences summarizing credit readiness and verification limits."\n'
        "  }\n\n"
        f"VERIFIED EVIDENCE JSON:\n{json.dumps(payload, default=str)[:12000]}"
    )

    raw, used_model, err = _generate_json_with_fallback(client, prompt, temperature=0.1, max_output_tokens=1500)
    if raw is None:
        err_name = type(err).__name__ if err else "UnknownError"
        return {
            "ai_status": "UNAVAILABLE",
            "ai_provider": "Google Gemini",
            "model_name": used_model,
            "semantic_identity_assessment": {
                "same_legal_entity": None,
                "reasoning": f"Gemini AI call failed safely ({err_name}); deterministic rule results preserved.",
            },
            "financial_coherence_assessment": {
                "coherent": None,
                "reasoning": "Unavailable due to AI provider error.",
            },
            "subtle_risk_signals": [],
            "recommended_officer_actions": ["Complete manual underwriter review due to AI service unavailability."],
            "ai_risk_delta": 0.0,
            "executive_credit_memo": f"Gemini AI Analyst encountered an error ({err_name}); deterministic verification score and mismatches remain authoritative.",
        }

    raw_delta = float(raw.get("ai_risk_delta") or 0.0)
    bounded_delta = max(0.0, min(15.0, round(raw_delta, 1)))

    sem_id = raw.get("semantic_identity_assessment")
    if not isinstance(sem_id, dict):
        sem_id = {"same_legal_entity": None, "reasoning": "Not assessed"}

    fin_coh = raw.get("financial_coherence_assessment")
    if not isinstance(fin_coh, dict):
        fin_coh = {"coherent": None, "reasoning": "Not assessed"}

    signals = [str(s).strip() for s in (raw.get("subtle_risk_signals") or []) if str(s).strip()][:5]
    actions = [str(a).strip() for a in (raw.get("recommended_officer_actions") or []) if str(a).strip()][:5]
    memo = str(raw.get("executive_credit_memo") or "").strip() or "Gemini AI completed structured underwriting review."

    return {
        "ai_status": "AI_ANALYZED",
        "ai_provider": "Google Gemini",
        "model_name": used_model,
        "semantic_identity_assessment": {
            "same_legal_entity": sem_id.get("same_legal_entity"),
            "reasoning": str(sem_id.get("reasoning") or ""),
        },
        "financial_coherence_assessment": {
            "coherent": fin_coh.get("coherent"),
            "reasoning": str(fin_coh.get("reasoning") or ""),
        },
        "subtle_risk_signals": signals,
        "recommended_officer_actions": actions,
        "ai_risk_delta": bounded_delta,
        "executive_credit_memo": memo,
    }


async def run_gemini_underwriting_analysis(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Async non-blocking Gemini AI Underwriting Analyst call with 45s timeout."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(_run_gemini_underwriting_sync, payload), timeout=45.0)
    except asyncio.TimeoutError:
        return {
            "ai_status": "UNAVAILABLE",
            "ai_provider": "Google Gemini",
            "model_name": get_gemini_model(),
            "semantic_identity_assessment": {
                "same_legal_entity": None,
                "reasoning": "Gemini AI request timed out after 45s; deterministic rules preserved.",
            },
            "financial_coherence_assessment": {
                "coherent": None,
                "reasoning": "Timed out awaiting AI response.",
            },
            "subtle_risk_signals": [],
            "recommended_officer_actions": ["Review deterministic cross-agent results manually."],
            "ai_risk_delta": 0.0,
            "executive_credit_memo": "Gemini AI Analyst timed out; deterministic rule engine evaluation remains intact.",
        }
