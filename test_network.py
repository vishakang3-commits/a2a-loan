"""
Comprehensive End-to-End Test Suite for Upgraded A2A Loan Underwriting Network.
Covers:
- Successful A2A discovery, consent verification, and HMAC signatures
- Live Sandbox GSTIN verification (SANDBOX_VERIFIED) + honest turnover scope
- Failed GSTIN format validation (FAILED) & unavailable external service handling
- MSME PDF / Image QR decoding, domain allowlist validation, and tampering checks
- Bank Statement PDF transaction extraction, monthly cash flow, masking & anomalies
- Separated underwriting layers & conservative decisioning (never auto-approving on docs/sandbox alone)
"""

import asyncio
from datetime import date, timedelta
import io
import os
import sys
import httpx
from reportlab.graphics.barcode import qr
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF
from reportlab.pdfgen import canvas

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def make_qr_pdf(lines, qr_payload=None, modified_after=False, creator=None):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    if creator:
        c.setCreator(creator)
        c.setProducer(creator)
    y = 770
    for line in lines:
        c.drawString(45, y, line)
        y -= 16
    if qr_payload:
        widget = qr.QrCodeWidget(qr_payload)
        bounds = widget.getBounds()
        w = bounds[2] - bounds[0]
        h = bounds[3] - bounds[1]
        d = Drawing(110, 110, transform=[110.0 / w, 0, 0, 110.0 / h, 0, 0])
        d.add(widget)
        renderPDF.draw(d, c, 430, 660)
    c.save()
    return buf.getvalue()


async def run_tests():
    print("=" * 72)
    print("Running A2A Upgraded Document Verification & Sandbox Test Suite")
    print("=" * 72)

    lender_port = os.getenv("PORT", "8000")
    base_url = f"http://127.0.0.1:{lender_port}"

    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. Health check all 4 agents
        print("\n[Test 1] Health Check Across All 4 FastAPI A2A Agents...")
        for port in [int(lender_port), 8001, 8002, 8003]:
            res = await client.get(f"http://127.0.0.1:{port}/health")
            assert res.status_code == 200, f"Port {port} health failed"
            print(f"  [PASS] Port {port}: healthy")

        # 2. A2A Agent Card discovery
        print("\n[Test 2] A2A Agent Card Discovery...")
        for port, label in [(8001, "GST Agent"), (8002, "MSME Agent"), (8003, "Banking Agent")]:
            res = await client.get(f"http://127.0.0.1:{port}/.well-known/agent.json")
            assert res.status_code == 200
            card = res.json()
            assert len(card.get("skills", [])) > 0
            print(f"  [PASS] {label}: {card['name']}")

        # 2b. Authentication & Hosting Security Checks
        print("\n[Test 2b] Auth Enforcement, Registration Lock & SSRF Guards...")
        import base64 as _b64
        app_pw = os.getenv("APP_PASSWORD", "").strip()
        basic_hdrs = {}
        if app_pw:
            r_site_unauth = await client.get(f"{base_url}/")
            assert r_site_unauth.status_code == 401, f"Expected Basic Auth 401 on / when APP_PASSWORD set, got {r_site_unauth.status_code}"
            tok_basic = _b64.b64encode(f"admin:{app_pw}".encode("utf-8")).decode("ascii")
            basic_hdrs = {"Authorization": f"Basic {tok_basic}"}
            r_site_ok = await client.get(f"{base_url}/", headers=basic_hdrs)
            assert r_site_ok.status_code == 200

        for prot_path in ["/api/applicants", "/api/audit-logs", "/api/integrations-status"]:
            r_unauth = await client.get(f"{base_url}{prot_path}")
            assert r_unauth.status_code == 401, f"Expected 401 on {prot_path}, got {r_unauth.status_code}"
        r_unauth_cfg = await client.post(f"{base_url}/api/integrations-config", json={"sandbox_base_url": "https://evil.example.com"})
        assert r_unauth_cfg.status_code == 401

        r_bad_login = await client.post(f"{base_url}/api/login", headers=basic_hdrs, json={"username": "random_unknown_user", "password": "any"})
        assert r_bad_login.status_code == 401, f"Unknown login must be rejected, got {r_bad_login.status_code}"

        r_reg = await client.post(f"{base_url}/api/register", headers=basic_hdrs, json={"full_name": "Evil User", "email": "evil@bank.test", "role": "Branch Credit Manager", "password": "pw"})
        assert r_reg.status_code == 403, f"Self-registration should default disabled (403), got {r_reg.status_code}"

        r_login = await client.post(
            f"{base_url}/api/login",
            headers=basic_hdrs,
            json={"username": "officer", "password": os.getenv("OFFICER_PASSWORD", "password123")},
        )
        assert r_login.status_code == 200, f"Valid officer login failed: {r_login.text}"
        tok = r_login.json()["token"]
        client.headers["Authorization"] = f"Bearer {tok}"

        # Non-admin (and hosted mode) must block /api/integrations-config
        r_cfg_block = await client.post(f"{base_url}/api/integrations-config", json={"sandbox_base_url": "https://attacker.example.com"})
        assert r_cfg_block.status_code == 403, f"Expected 403 on integrations-config, got {r_cfg_block.status_code}"
        print("  [PASS] Protected routes require Bearer auth, open login/register blocked, and /api/integrations-config locked.")

        # 3. Dynamic conservative decisioning checks (zero synthetic DB reliance)
        print("\n[Test 3] Conservative Decisioning on Dynamic Cases (No Sample DB)...")
        from datetime import date as _dt, timedelta as _td
        _today = _dt.today().isoformat()
        _valid3 = (_dt.today() + _td(days=3)).isoformat()

        r1 = await client.post(f"{base_url}/api/verify-manual-input", json={
            "business_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "consent_status": "VALID",
            "gstin": "24ABKCS2033B1ZV",
            "claimed_annual_revenue": 2500000,
            "official_gst_sales": 2500000,
            "msme_udyam_number": "UDYAM-GJ-01-0020331",
            "msme_enterprise_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "bank_name": "HDFC Bank",
            "bank_account_number": "HDFC-1234567890",
            "bank_account_holder": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "bank_total_credits": 2550000,
            "confirmation_authority": "HDFC Bank Commercial Branch",
            "confirmation_holder_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "confirmation_bank_account": "HDFC-1234567890",
            "confirmation_issue_date": _today,
            "confirmation_valid_until": _valid3,
        })
        assert r1.status_code == 200
        d1 = r1.json()["verification"]
        assert d1["recommendation"] == "FLAGGED_FOR_LOAN_OFFICER_REVIEW"
        print(f"  [PASS] Clean dynamic case requires Officer Review (no auto-approve without live MSME/Bank): {d1['recommendation']}")

        r2 = await client.post(f"{base_url}/api/verify-manual-input", json={
            "business_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "consent_status": "VALID",
            "gstin": "24ABKCS2033B1ZV",
            "claimed_annual_revenue": 9000000,
            "official_gst_sales": 2500000,
            "msme_udyam_number": "UDYAM-GJ-01-0020331",
            "bank_account_number": "HDFC-1234567890",
            "bank_total_credits": 1500000,
            "confirmation_bank_account": "HDFC-1234567890",
            "confirmation_issue_date": _today,
            "confirmation_valid_until": _valid3,
        })
        assert r2.status_code == 200
        d2 = r2.json()["verification"]
        assert d2["recommendation"] == "REJECTED"
        assert any(m["category"] == "INCOME_INFLATION" for m in d2["mismatches"])
        print("  [PASS] Dynamic Revenue Inflation caught -> REJECTED")

        r3 = await client.post(f"{base_url}/api/verify-manual-input", json={
            "business_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "consent_status": "EXPIRED",
            "gstin": "24ABKCS2033B1ZV",
            "claimed_annual_revenue": 2500000,
            "msme_udyam_number": "UDYAM-GJ-01-0020331",
            "bank_account_number": "HDFC-1234567890",
            "bank_total_credits": 2550000,
            "confirmation_bank_account": "HDFC-1234567890",
            "confirmation_issue_date": _today,
            "confirmation_valid_until": _valid3,
        })
        assert r3.status_code == 200
        d3 = r3.json()["verification"]
        assert d3["recommendation"] in ("REJECTED", "FLAGGED_FOR_LOAN_OFFICER_REVIEW")
        assert any(m["category"] == "CONSENT_AUTHORIZATION_FAILURE" for m in d3["mismatches"])
        print(f"  [PASS] Dynamic Expired Consent caught -> {d3['recommendation']}")

        r4 = await client.post(f"{base_url}/api/verify-manual-input", json={
            "business_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "consent_status": "VALID",
            "gstin": "24ABKCS2033B1ZV",
            "claimed_annual_revenue": 2500000,
            "msme_udyam_number": "UDYAM-GJ-01-0020331",
            "msme_status": "SUSPENDED",
            "bank_account_number": "HDFC-1234567890",
            "bank_total_credits": 2550000,
            "confirmation_bank_account": "HDFC-1234567890",
            "confirmation_issue_date": _today,
            "confirmation_valid_until": _valid3,
        })
        assert r4.status_code == 200
        d4 = r4.json()["verification"]
        assert d4["recommendation"] == "REJECTED"
        assert any(m["category"] == "ENTITY_STATUS_MISMATCH" for m in d4["mismatches"])
        print("  [PASS] Dynamic Suspended MSME caught -> REJECTED")

        # 4. Real 3-Portal PDF Upload with QR code on official govt domain + Live Sandbox GSTIN + Bank PDF Transactions
        print("\n[Test 4] Successful Sandbox GSTIN + Valid Official QR MSME PDF + Real Bank PDF...")
        consent_pdf = make_qr_pdf([
            "BUSINESS NAME: SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "GSTIN: 24ABKCS2033B1ZV",
            "MSME UDYAM REGISTRATION: UDYAM-GJ-01-0020331",
            "BANK ACCOUNT: HDFC-1234567890",
            "CLAIMED GST TURNOVER: Rs. 25,00,000",
            "DIGITAL SECURITY TOKEN: CNS-APP-SBX1.VALID.tax:gst:filings+registry:msme:udyam+cpa:bank:statement.1999999999"
        ])
        msme_pdf = make_qr_pdf(
            [
                "UDYAM REGISTRATION NUMBER: UDYAM-GJ-01-0020331",
                "NAME OF ENTERPRISE: SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
                "TYPE OF ENTERPRISE: SMALL ENTERPRISE",
                "MAJOR ACTIVITY: SERVICES",
                "DATE OF INCORPORATION: 06/02/2023",
                "ADDRESS: Ahmedabad, Gujarat",
                "OFFICIAL REGISTRY STATUS: ACTIVE",
                "STANDING ASSESSMENT: GOOD_STANDING",
            ],
            qr_payload="https://udyamregistration.gov.in/verify?udyam=UDYAM-GJ-01-0020331"
        )
        bank_pdf = make_qr_pdf([
            "BANK NAME: HDFC Bank Ltd.",
            "ACCOUNT NUMBER: HDFC-1234567890",
            "ACCOUNT HOLDER: SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "10/04/2025 NEFT CR CLIENT INVOICE 12,00,000.00 14,50,000.00",
            "15/06/2025 RTGS CR CLIENT RETAINER 12,00,000.00 26,50,000.00",
            "20/08/2025 TERM LOAN DISBURSEMENT CR 4,00,000.00 30,50,000.00",
            "OPERATING CASH FLOW: POSITIVE",
            "INWARD CHEQUE BOUNCES: 0",
        ])

        r_real = await client.post(
            f"{base_url}/api/upload-3-portals",
            files={
                "consent_file": ("consent.pdf", consent_pdf, "application/pdf"),
                "msme_file": ("msme.pdf", msme_pdf, "application/pdf"),
                "bank_file": ("bank.pdf", bank_pdf, "application/pdf"),
            },
        )
        assert r_real.status_code == 200
        d_real = r_real.json()
        ver_real = d_real["verification"]
        layers = ver_real["verification_layers"]
        gst_art = ver_real["collected_artifacts"]["TaxRecordsOffice"]["artifacts"][0]["data"]
        msme_art = ver_real["collected_artifacts"]["CompanyRegistry"]["artifacts"][0]["data"]
        bank_art = ver_real["collected_artifacts"]["AccountantsFirm"]["artifacts"][0]["data"]

        assert gst_art["verification_status"] == "SANDBOX_VERIFIED"
        assert gst_art["gstr1_gstr3b_verified"] is False
        assert gst_art["turnover_verified"] is False
        assert msme_art["qr_detected"] is True
        assert msme_art["qr_domain_allowlisted"] is True
        assert msme_art["qr_certificate_match"] == "MATCHED"
        assert msme_art["verification_status"] == "DOCUMENT_CHECKED"
        assert bank_art["account_number_masked"] == "XXXX-1234567890"
        assert bank_art["verified_bank_total_credits"] == 2800000.0
        assert bank_art["non_revenue_credits"] == 400000.0
        assert bank_art["bank_origin_authenticated"] is False
        assert ver_real["recommendation"] == "FLAGGED_FOR_LOAN_OFFICER_REVIEW"
        print(f"  [PASS] GST: {gst_art['verification_status']} | MSME: {msme_art['verification_status']} (QR matched) | Bank: {bank_art['verification_status']} | Final: {ver_real['recommendation']}")

        # 5. Failed Verification: Invalid GSTIN + Untrusted QR Domain + PDF Editing Tool Tampering
        print("\n[Test 5] Failed Verification: Invalid GSTIN + Untrusted QR Domain + Tampering Tool...")
        bad_consent = make_qr_pdf([
            "BUSINESS NAME: Rogue Corp India",
            "GSTIN: INVALIDGST123",
            "MSME UDYAM REGISTRATION: UDYAM-MH-01-0055555",
            "BANK ACCOUNT: SBI-99887766",
            "CLAIMED GST TURNOVER: Rs. 50,00,000",
            "DIGITAL SECURITY TOKEN: CNS-APP-BAD1.VALID.tax:gst:filings+registry:msme:udyam+cpa:bank:statement.1999999999"
        ])
        bad_msme = make_qr_pdf(
            [
                "UDYAM REGISTRATION NUMBER: UDYAM-MH-01-0055555",
                "NAME OF ENTERPRISE: Rogue Corp India",
                "OFFICIAL REGISTRY STATUS: ACTIVE",
            ],
            qr_payload="https://fake-udyam-phishing.example.com/cert?id=123",
            creator="Canva / iLovePDF Editor",
        )
        bad_bank = make_qr_pdf([
            "BANK NAME: State Bank of India",
            "ACCOUNT NUMBER: SBI-99887766",
            "ACCOUNT HOLDER: Rogue Corp India",
            "TOTAL VERIFIED INFLOWS / CREDITS: Rs. 5,00,000",
            "OPERATING CASH FLOW: NEGATIVE",
            "INWARD CHEQUE BOUNCES: 4",
        ], creator="Adobe Photoshop PDF")

        r_bad = await client.post(
            f"{base_url}/api/upload-3-portals",
            files={
                "consent_file": ("bad_consent.pdf", bad_consent, "application/pdf"),
                "msme_file": ("bad_msme.pdf", bad_msme, "application/pdf"),
                "bank_file": ("bad_bank.pdf", bad_bank, "application/pdf"),
            },
        )
        assert r_bad.status_code == 200
        d_bad = r_bad.json()["verification"]
        cats_bad = {m["category"] for m in d_bad["mismatches"]}
        assert d_bad["recommendation"] == "REJECTED"
        assert "GSTIN_VALIDATION_FAILURE" in cats_bad
        assert "QR_TAMPERING_OR_UNTRUSTED_DOMAIN" in cats_bad
        assert "DOCUMENT_TAMPERING_INDICATORS" in cats_bad
        assert "INCOME_INFLATION" in cats_bad
        assert "BANK_DOCUMENT_ANOMALIES" in cats_bad
        print(f"  [PASS] Caught all anomalies -> {d_bad['recommendation']} (Risk {d_bad['risk_score']}/100): {sorted(cats_bad)}")

        # 6. Direct Port 8002 & Port 8003 endpoints + Unavailable / Missing Document Handling
        print("\n[Test 6] Direct Port 8002/8003 Endpoints & Missing Document Handling...")
        r_msme_direct = await client.post("http://127.0.0.1:8002/api/verify-msme-file", files={"file": ("msme.pdf", msme_pdf, "application/pdf")})
        assert r_msme_direct.status_code == 200
        assert r_msme_direct.json()["qr_analysis"]["qr_detected"] is True

        r_bank_direct = await client.post("http://127.0.0.1:8003/api/analyze-statement-pdf", files={"file": ("bank.pdf", bank_pdf, "application/pdf")})
        assert r_bank_direct.status_code == 200
        assert r_bank_direct.json()["transactions_extracted_count"] >= 3

        # Missing MSME/Bank docs with missing consent -> blocked cleanly (not approved)
        r_missing = await client.post(f"{base_url}/api/verify-3-portals", json={"consent_content": "", "msme_content": "", "bank_content": ""})
        assert r_missing.status_code == 200
        d_miss = r_missing.json()["verification"]
        assert d_miss["recommendation"] in ("REJECTED", "FLAGGED_FOR_LOAN_OFFICER_REVIEW")
        assert any(m["category"] == "CONSENT_AUTHORIZATION_FAILURE" for m in d_miss["mismatches"])
        print(f"  [PASS] Direct Port 8002/8003 & Missing Document/Consent rejection verified ({d_miss['recommendation']}).")

        # 7. Portal 4: Bank Confirmation Letter (4-Day Date Validity & Bank A/C Cross-Check)
        print("\n[Test 7] Portal 4 Bank Confirmation Letter (4-Day Date Window & Bank A/C Match)...")
        today_dt = date.today()
        valid_3d = (today_dt + timedelta(days=3)).isoformat()
        invalid_10d = (today_dt + timedelta(days=10)).isoformat()

        good_conf_pdf = make_qr_pdf([
            "BANK ACCOUNT CONFIRMATION LETTER FOR COMMERCIAL LOAN",
            "ISSUING BANK: HDFC Bank Ltd. - Ahmedabad Commercial Branch",
            "ACCOUNT HOLDER: SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "BANK ACCOUNT NUMBER: HDFC-1234567890",
            f"ISSUE DATE: {today_dt.isoformat()}",
            f"VALID UNTIL: {valid_3d}",
        ])
        r_4good = await client.post(
            f"{base_url}/api/upload-4-portals",
            files={
                "consent_file": ("consent.pdf", consent_pdf, "application/pdf"),
                "msme_file": ("msme.pdf", msme_pdf, "application/pdf"),
                "bank_file": ("bank.pdf", bank_pdf, "application/pdf"),
                "confirmation_file": ("govt_conf.pdf", good_conf_pdf, "application/pdf"),
            },
        )
        assert r_4good.status_code == 200
        d_4good = r_4good.json()["verification"]
        conf_info_good = d_4good["three_way_comparison"]["confirmation_letter"]
        assert conf_info_good["provided"] is True
        assert conf_info_good["date_valid_4_days"] is True
        assert conf_info_good["bank_account_matched"] is True
        assert not any(
            m["category"] in ("CONFIRMATION_LETTER_DATE_INVALID", "BANK_ACCOUNT_NUMBER_MISMATCH")
            for m in d_4good["mismatches"]
        )
        print(f"  [PASS] Valid 3-day Confirmation Letter & matching A/C passed ({conf_info_good['days_remaining']} days remaining).")

        # Case B: Date window > 4 days (invalid legitimacy) + Mismatched Account Number
        bad_conf_pdf = make_qr_pdf([
            "BANK ACCOUNT CONFIRMATION LETTER FOR COMMERCIAL LOAN",
            "ISSUING BANK: State Bank of India - Commercial Branch",
            "ACCOUNT HOLDER: SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
            "BANK ACCOUNT NUMBER: SBI-9998887776",
            f"ISSUE DATE: {today_dt.isoformat()}",
            f"VALID UNTIL: {invalid_10d}",
        ])
        r_4bad = await client.post(
            f"{base_url}/api/upload-4-portals",
            files={
                "consent_file": ("consent.pdf", consent_pdf, "application/pdf"),
                "msme_file": ("msme.pdf", msme_pdf, "application/pdf"),
                "bank_file": ("bank.pdf", bank_pdf, "application/pdf"),
                "confirmation_file": ("bad_conf.pdf", bad_conf_pdf, "application/pdf"),
            },
        )
        assert r_4bad.status_code == 200
        d_4bad = r_4bad.json()["verification"]
        cats_4bad = {m["category"] for m in d_4bad["mismatches"]}
        assert d_4bad["recommendation"] == "REJECTED"
        assert "CONFIRMATION_LETTER_DATE_INVALID" in cats_4bad
        assert "BANK_ACCOUNT_NUMBER_MISMATCH" in cats_4bad
        print(f"  [PASS] >4-Day Validity & Bank A/C Mismatch caught -> {d_4bad['recommendation']}: {sorted(cats_4bad)}")

        # Case C: Manual input verification with 4-day Bank Confirmation Letter
        r_manual = await client.post(
            f"{base_url}/api/verify-manual-input",
            json={
                "business_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
                "consent_status": "VALID",
                "gstin": "24ABKCS2033B1ZV",
                "claimed_annual_revenue": 2500000,
                "official_gst_sales": 2500000,
                "msme_udyam_number": "UDYAM-GJ-01-0020331",
                "msme_enterprise_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
                "bank_name": "HDFC Bank",
                "bank_account_number": "HDFC-1234567890",
                "bank_account_holder": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
                "bank_total_credits": 2550000,
                "inward_cheque_bounces": 0,
                "operating_cash_flow": "POSITIVE",
                "confirmation_authority": "HDFC Bank Commercial Branch",
                "confirmation_holder_name": "SANDBOX FINANCIAL TECHNOLOGIES PRIVATE LIMITED",
                "confirmation_bank_account": "HDFC-1234567890",
                "confirmation_issue_date": today_dt.isoformat(),
                "confirmation_valid_until": valid_3d,
            },
        )
        assert r_manual.status_code == 200
        d_manual = r_manual.json()["verification"]
        conf_manual = d_manual["three_way_comparison"]["confirmation_letter"]
        assert conf_manual["date_valid_4_days"] is True
        assert conf_manual["bank_account_matched"] is True
        print("  [PASS] Manual input Portal 4 confirmation check verified cleanly.")

        # 8. Hybrid Gemini AI Underwriting Node & Guardrail Verification
        print("\n[Test 8] Hybrid Gemini AI Underwriting Analyst & Guardrails...")
        r_ai = await client.get(f"{base_url}/api/integrations-status")
        assert r_ai.status_code == 200
        ai_cfg = r_ai.json()
        assert "ai_model" in ai_cfg and "ai_configured" in ai_cfg

        ai_out = d_4good.get("ai_assessment") or {}
        assert ai_out.get("model_name")
        assert ai_out.get("guardrail_note")
        if ai_cfg.get("ai_configured"):
            assert ai_out.get("ai_status") == "AI_ANALYZED", f"Expected live AI_ANALYZED, got: {ai_out}"
        else:
            assert ai_out.get("ai_status") == "UNAVAILABLE"
        print(f"  [PASS] Pipeline returned ai_assessment: status={ai_out.get('ai_status')}, model={ai_out.get('model_name')}")

        # Unit check: verify AI node respects conservative guardrails even when AI flags issues
        import underwriting.workflow as wf_mod
        orig_ai_fn = wf_mod.run_gemini_underwriting_analysis

        async def _mock_ai_flag(_payload):
            return {
                "ai_status": "AI_ANALYZED",
                "ai_provider": "Google Gemini",
                "model_name": "gemini-2.5-flash",
                "semantic_identity_assessment": {"same_legal_entity": False, "reasoning": "Name variation requires officer check."},
                "financial_coherence_assessment": {"coherent": True, "reasoning": "Cash flows consistent."},
                "subtle_risk_signals": ["Minor legal suffix difference"],
                "recommended_officer_actions": ["Verify incorporation certificate"],
                "ai_risk_delta": 10.0,
                "executive_credit_memo": "Mocked Gemini analyst test memo.",
            }

        wf_mod.run_gemini_underwriting_analysis = _mock_ai_flag
        try:
            # Must NEVER downgrade REJECTED
            rej_out = await wf_mod.ai_underwriting_analyst_node({
                "applicant": {"id": "T-REJ", "business_name": "Test Corp"},
                "trace_id": "trace-t1",
                "verification_layers": {},
                "three_way_comparison": {},
                "mismatches": [],
                "policy_citations": [],
                "risk_score": 80.0,
                "recommendation": "REJECTED",
                "summary_explanation": "Rejected by rules",
                "execution_timeline": [],
            })
            assert rej_out["recommendation"] == "REJECTED"
            assert rej_out["risk_score"] == 90.0

            # Must escalate RECOMMEND_APPROVAL when AI detects subtle signals/identity mismatch
            esc_out = await wf_mod.ai_underwriting_analyst_node({
                "applicant": {"id": "T-ESC", "business_name": "Test Corp"},
                "trace_id": "trace-t2",
                "verification_layers": {},
                "three_way_comparison": {},
                "mismatches": [],
                "policy_citations": [],
                "risk_score": 10.0,
                "recommendation": "RECOMMEND_APPROVAL",
                "summary_explanation": "Clean rules",
                "execution_timeline": [],
            })
            assert esc_out["recommendation"] == "FLAGGED_FOR_LOAN_OFFICER_REVIEW"
            assert esc_out["risk_score"] == 20.0
            assert any(m["category"] == "AI_SEMANTIC_IDENTITY_ALERT" for m in esc_out["mismatches"])
        finally:
            wf_mod.run_gemini_underwriting_analysis = orig_ai_fn
        print("  [PASS] AI Underwriting Guardrails verified (cannot downgrade REJECTED; escalates subtle signals).")

        # 9. Image-only Scanned Bank Statement PDF (OCR + Vision) & Empty Cashflow Guardrail
        print("\n[Test 9] Scanned Image-Only Bank PDF Arithmetic & Empty Cashflow Guardrail...")
        import fitz

        txt_stmt = make_qr_pdf([
            "CITY UNION BANK LTD",
            "ACCOUNT NO: CA-500101013990272",
            "CUSTOMER DETAILS: PRECISION BIOMETRIC INDIA PRIVATE LIMITED",
            "STATEMENT OF ACCOUNT from 01/11/2026 to 30/11/2026",
            "02/11/2026 TO ONL UPI/DR/132235221444/SAI 50.00 7,965.85",
            "02/11/2026 BY ONL UPI/CR/667244573752/GANESH 3,000.00 10,541.85",
            "30/11/2026 BY ONL REVERSAL FOR JOURNAL 211.00 8,754.26",
            "30/11/2026 TO ONL UPI/DR/633406185304/BISMILLA 108.00 7,729.26",
            "TOTAL 22,088.59 21,802.00 7,729.26",
        ])
        # Rasterize into image-only PDF so pdfplumber/pypdf have zero embedded text layer
        src_doc = fitz.open(stream=txt_stmt, filetype="pdf")
        img_pdf = fitz.open()
        for page in src_doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            p_new = img_pdf.new_page(width=page.rect.width, height=page.rect.height)
            p_new.insert_image(page.rect, stream=pix.tobytes("png"))
        scanned_bank_pdf = img_pdf.tobytes()
        src_doc.close()
        img_pdf.close()

        r_scan = await client.post(
            "http://127.0.0.1:8003/api/analyze-statement-pdf",
            files={"file": ("cub_nov_2026.pdf", scanned_bank_pdf, "application/pdf")},
        )
        assert r_scan.status_code == 200
        d_scan = r_scan.json()
        assert abs(d_scan["verified_bank_total_credits"] - 21802.00) < 1.0, f"Unexpected credits: {d_scan}"
        assert abs(d_scan["verified_bank_total_debits"] - 22088.59) < 1.0, f"Unexpected debits: {d_scan}"
        assert abs(d_scan["average_monthly_credits"] - 21802.00) < 1.0, f"Unexpected avg monthly credits: {d_scan}"
        assert abs(d_scan["average_bank_balance"] - 7872.56) < 1.0, f"Unexpected avg balance: {d_scan}"
        assert d_scan["operating_cash_flow"] == "NEGATIVE", f"Expected NEGATIVE cash flow, got {d_scan}"
        assert abs(d_scan["net_cash_flow"] - (-286.59)) < 1.0
        print(f"  [PASS] Image-only CUB PDF extracted cleanly -> CR Rs.{d_scan['verified_bank_total_credits']:,.2f}, DR Rs.{d_scan['verified_bank_total_debits']:,.2f}, Bal Rs.{d_scan['average_bank_balance']:,.2f}, CF={d_scan['operating_cash_flow']}")

        # Case B: Blank PDF with 0 credits/debits must report UNAVAILABLE (never POSITIVE!)
        blank_pdf = make_qr_pdf(["UNREADABLE BLANK DOCUMENT"])
        r_blank = await client.post(
            "http://127.0.0.1:8003/api/analyze-statement-pdf",
            files={"file": ("blank.pdf", blank_pdf, "application/pdf")},
        )
        assert r_blank.status_code == 200
        d_blank = r_blank.json()
        assert d_blank["operating_cash_flow"] == "UNAVAILABLE", f"Empty statement must NOT be POSITIVE: {d_blank}"
        print(f"  [PASS] Blank/unreadable statement cash flow guard verified -> {d_blank['operating_cash_flow']}")

        # Case C: Tampered statement (white-out rectangle + overlaid FreeText + SB- Savings account for Pvt Ltd)
        tamper_doc = fitz.open(stream=scanned_bank_pdf, filetype="pdf")
        tp0 = tamper_doc[0]
        tp0.draw_rect(fitz.Rect(140, 620, 460, 700), color=(1, 1, 1), fill=(1, 1, 1))
        tp0.add_freetext_annot(fitz.Rect(145, 650, 450, 690), "CUSTOMER DETAILS: M/S PRECISION BIOMETRIC INDIA PRIVATE LIMITED .")
        tamper_doc.set_metadata({"creator": "Microsoft Edge", "producer": "Skia/PDF"})
        tampered_pdf = tamper_doc.tobytes()
        tamper_doc.close()

        r_tamper = await client.post(
            "http://127.0.0.1:8003/api/analyze-statement-pdf",
            files={"file": ("tampered_cub.pdf", tampered_pdf, "application/pdf")},
        )
        assert r_tamper.status_code == 200
        d_tamper = r_tamper.json()
        assert d_tamper["tampering_suspected"] is True
        assert d_tamper["tampering_risk"] == "HIGH"
        assert len(d_tamper["document_integrity_indicators"]) >= 2
        print(f"  [PASS] Tampered Bank PDF detected -> Risk={d_tamper['tampering_risk']}: {d_tamper['document_integrity_indicators'][:2]}")

    print("\n" + "=" * 72)
    print("  [SUCCESS] ALL UPGRADED A2A VERIFICATION & SECURITY TESTS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    asyncio.run(run_tests())
