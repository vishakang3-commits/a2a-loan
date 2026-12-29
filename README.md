# A2A Cross-Bank Loan Underwriting & Document Verification Network

A federated multi-agent commercial loan verification system built with **4 independent FastAPI A2A microservices**, **LangGraph**, **Google Gemini AI** (`gemini-3.5-flash-lite` + `gemini-embedding-001`), **Qdrant**, **Langfuse**, **Sandbox.co.in GSTIN API**, **PyMuPDF + OpenCV QR + OCR inspection**, and **document-based bank statement forensics**.

---

## Architecture Overview

```
                     ┌───────────────────────────────────────────────────┐
                     │     Lender Underwriting Agent (Port :8000)        │
                     │  LangGraph + Gemini AI + Qdrant + 4-Portal Console│
                     └─────────┬───────────────┬───────────────┬─────────┘
                               │ A2A Protocol  │               │
                               ▼               ▼               ▼
              ┌────────────────────┐ ┌──────────────────┐ ┌──────────────────────┐
              │  GST / Tax Agent   │ │ MSME Udyam Agent │ │ Banking / CPA Agent  │
              │    (Port :8001)    │ │   (Port :8002)   │ │     (Port :8003)     │
              │ Sandbox GSTIN API  │ │ PDF/Image/QR/OCR │ │ PDF + OCR + Vision   │
              └────────────────────┘ └──────────────────┘ └──────────────────────┘
```

### Preserved A2A Guarantees
- **Agent Discovery**: Polls `/.well-known/agent.json` on Ports `8001`, `8002`, and `8003`.
- **Async Task Lifecycle**: `POST /a2a/tasks` dispatch and `GET /a2a/tasks/{task_id}` polling.
- **Consent Enforcement**: Cryptographic token structure, expiry, applicant match, and scope validation (`tax:gst:filings`, `registry:msme:udyam`, `cpa:bank:statement`).
- **HMAC-SHA256 Integrity**: Artifacts signed by issuer keys and verified on collection.
- **Selective Disclosure**: Confidential transaction rows and promoter identifiers withheld from disclosed artifacts.

---

## 4-Portal Verification Workflow

1. **Portal 1 — Borrower Consent Form / Application**: Validates consent token scopes, expiry, and business identity (supports `.pdf`, `.txt`, `.pptx`, `.json`).
2. **Portal 2 — MSME / Udyam Certificate (Port 8002)**:
   - Accepts PDF and image uploads (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`).
   - Extracts text via **PyMuPDF** + **Tesseract OCR** (`pytesseract`) and decodes QR codes via **OpenCV** (`QRCodeDetector`).
   - Checks QR URLs against an explicit Indian Government domain allowlist (`udyamregistration.gov.in`, `msme.gov.in`, `apisetu.gov.in`, `digilocker.gov.in`).
   - Inspects PDF metadata, creation/modification timestamps, fonts, and overlapping blocks for tampering indicators.
   - Optional Stage 1/2 **Surepass Udyam API** (`SUREPASS_API_TOKEN`), or honest `DOCUMENT_CHECKED` / `MANUAL_REVIEW` status when live verification is unavailable.
3. **Portal 3 — GST Verification (Port 8001)** & **Bank Statement Analysis (Port 8003)**:
   - **GST Agent (`8001`)**: Validates 15-character GSTIN format and queries **Sandbox.co.in GSTIN API** (`SANDBOX_API_KEY`, `SANDBOX_API_SECRET`) for legal/trade name, state, registration date, and status. Explicitly marks `gstr1_gstr3b_verified = False` and `turnover_verified = False` for basic GSTIN lookups.
   - **Banking Agent (`8003`)**: Document-based analysis using **pdfplumber**, **PyMuPDF**, **Tesseract OCR** fallback, and **Gemini Vision** fallback for image-only/scanned bank PDFs. Computes exact credits, debits, average monthly credits, opening/closing average balance, net cash flow (`UNAVAILABLE` when no transactions can be extracted), inward cheque bounces, and non-revenue inflows (reversals, loans, self-transfers). Masks account numbers (`XXXX-...`) and inspects for PDF overlay annotations, white-out boxes, and visual tampering (`bank_origin_authenticated = False`).
4. **Portal 4 — Bank Confirmation Letter**:
   - Enforces a **strict 4-day validity window** (`issue_date` to `valid_until`).
   - Cross-checks account number and account holder name against the Portal 3 Bank Statement and application details.

---

## Hybrid Google Gemini AI Integration

Configured in [`common/ai_underwriter.py`](common/ai_underwriter.py) and [`underwriting/policy_store.py`](underwriting/policy_store.py):
- **Underwriting Reasoning (`gemini-3.5-flash-lite`)**: Runs inside the LangGraph `ai_underwriting_analyst_node` with automatic fallback (`gemini-3.1-flash-lite-preview`, `gemini-3-flash-preview`) and enforces Google's minimum `10s` server deadline. Produces semantic entity comparisons, financial coherence checks, subtle risk signals, and an executive credit memo.
- **Conservative Guardrails**: AI risk adjustment (`ai_risk_delta`) is strictly bounded (`+0` to `+15`) and can never override hard deterministic rejections or waive required loan officer review when live government/bank APIs are absent.
- **Policy Embeddings (`gemini-embedding-001`)**: Semantic retrieval over underwriting policies in Qdrant (with deterministic local fallback if unconfigured).
- **Document & Vision Fallbacks**: Structured JSON field extraction on messy OCR text plus multimodal PDF visual tampering inspection and scanned bank PDF extraction.

---

## Standardized Verification Statuses

| Status | Meaning |
|---|---|
| `LIVE_VERIFIED` | Verified via an authorized live production API |
| `SANDBOX_VERIFIED` | Verified using Sandbox.co.in GSTIN compliance API |
| `DOCUMENT_CHECKED` | Document extraction, QR allowlist / PDF consistency checks passed |
| `MANUAL_REVIEW` | Human verification required (tampering alerts, missing QR, or no live API) |
| `FAILED` | Validation failed (invalid GSTIN/Udyam, suspended entity, mismatch, 4-day letter failure) |
| `UNAVAILABLE` | External API unavailable/unconfigured or unreadable/empty statement |

**Final Decisions (`0–100` Risk Score):**
- `RECOMMEND_APPROVAL` (only when live authorized checks verify sources cleanly)
- `FLAGGED_FOR_LOAN_OFFICER_REVIEW` (when live APIs are missing/inconclusive or non-critical warnings exist)
- `REJECTED` (critical discrepancies, invalid/cancelled GSTIN, QR/PDF tampering, suspended MSME, severe income inflation, Bank Confirmation Letter mismatch/expiry, consent failure)

---

## Key HTTP Endpoints (Port 8000)
- `GET /` — 4-Portal Underwriting Web Console
- `GET /health` (and `/healthz`) — Fast public health-check endpoint for Render/Docker probes
- `GET /health/cluster` — Deep health check verifying Lender (`$PORT`) + internal agents (`8001`–`8003`)
- `POST /api/upload-4-portals` (alias `POST /api/upload-3-portals`) — Upload documents across all 4 portals
- `POST /api/verify-manual-input` — Run full verification directly from manual form values
- `GET /api/verify-gst?gstin=<GSTIN>` — Direct Sandbox.co.in GSTIN lookup
- `GET /api/integrations-status` / `POST /api/integrations-config` — Inspect and configure runtime API status
- `GET /api/agent-cards` / `GET /api/traces` / `POST /api/officer-decision` — A2A discovery, traces, and officer override

---

## Local Development Setup & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Optional for scanned PDFs: install Tesseract OCR on your system PATH so `pytesseract` can run local OCR alongside Gemini Vision fallback.)*

### 2. Configure `.env` (Never Commit `.env` or API Keys)
Copy `.env.example` to `.env` and fill in your own keys:
```ini
# Optional: Stage 1/2 MSME Udyam API
SUREPASS_BASE_URL=https://kyc-api.surepass.io
SUREPASS_API_TOKEN=

# Stage 1 GSTIN Verification (Sandbox.co.in)
SANDBOX_BASE_URL=https://test-api.sandbox.co.in
SANDBOX_API_KEY=your_sandbox_key
SANDBOX_API_SECRET=your_sandbox_secret

# Google Gemini AI (Underwriting, Vision & Embeddings)
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```
*(Or click **API Keys** in the top right of the web portal.)*

### 3. Start All 4 Agents
```bash
python run_network.py
```
Open **[http://localhost:8000](http://localhost:8000)**.

### 4. Run Automated Tests
```bash
python test_network.py
```
Covers health checks (`[Test 1]`), A2A card discovery (`[Test 2]`), conservative rule decisions (`[Test 3]`), Sandbox GSTIN + QR MSME + Bank PDF (`[Test 4]`), anomaly/tampering rejection (`[Test 5]`), missing doc/consent checks (`[Test 6]`), Portal 4 4-day confirmation window & account match (`[Test 7]`), Gemini AI analyst & guardrails (`[Test 8]`), and scanned bank PDF math, empty cashflow guard & overlay tampering detection (`[Test 9]`).

---

## Deploying to Render (Docker)

The [`Dockerfile`](Dockerfile) runs all 4 A2A agents inside a single container via `run_network.py`:
- **Public Web Service**: Lender Underwriting Agent & Dashboard binds automatically to `0.0.0.0:$PORT` (Render injects `PORT`, e.g., `10000`).
- **Internal A2A Agents**: Tax/GST (`127.0.0.1:8001`), MSME Registry (`127.0.0.1:8002`), and Banking (`127.0.0.1:8003`) run internally in the same container.
- **System Dependencies Included**: `tesseract-ocr`, `tesseract-ocr-eng`, `poppler-utils`, `libgl1`, `libglib2.0-0`, `libgomp1`.

### Step-by-Step Render Setup
1. Push your approved repository changes to GitHub (never commit `.env`).
2. In the **Render Dashboard**, click **New +** -> **Web Service**.
3. Connect your GitHub repository: `vishakang3-commits/a2a-loan`.
4. Configure service settings:
   - **Language / Runtime**: `Docker`
   - **Branch**: `main`
   - **Root Directory**: *(leave blank)*
   - **Dockerfile Path**: `./Dockerfile` *(auto-detected)*
   - **Docker Command**: *(leave blank — defaults to `python run_network.py`)*
   - **Instance Type**: **Standard (2 GB RAM)** recommended *(4 FastAPI processes + PyMuPDF + OpenCV + Tesseract OCR can exceed 512 MB Starter memory during heavy PDF analysis)*
   - **Health Check Path**: `/health/cluster` *(monitors Lender + all 3 internal agents on `8001`–`8003` and returns `503` if any internal agent drops; `/health` checks Lender only)*
5. Add **Environment Variables** in Render (**Environment** tab):
   - `GEMINI_API_KEY` — Your Google AI Studio Gemini API key *(required for AI analyst, embeddings, and Vision PDF fallback)*
   - `GEMINI_MODEL` — `gemini-3.5-flash-lite`
   - `SANDBOX_BASE_URL` — `https://test-api.sandbox.co.in` *(or production URL)*
   - `SANDBOX_API_KEY` — Your Sandbox.co.in API key
   - `SANDBOX_API_SECRET` — Your Sandbox.co.in API secret
   - `SUREPASS_BASE_URL` — `https://kyc-api.surepass.io` *(optional)*
   - `SUREPASS_API_TOKEN` — Your Surepass token *(optional; leave empty for local MSME doc/QR verification)*
   - `OFFICER_PASSWORD` / `ACCOUNTANT_PASSWORD` / `ADMIN_PASSWORD` — Custom login passwords for the portal accounts *(strongly recommended for public Render URLs)*
   - `APP_PASSWORD` — *(Optional)* Adds an extra browser HTTP Basic Auth gate across the whole site (username: `admin`, password: `APP_PASSWORD`) while keeping `/health*` open for Render probes
   - *(Do **not** set `PORT` to `8001`, `8002`, or `8003` — let Render inject `PORT` automatically. Note: `ALLOW_RUNTIME_KEY_CONFIG=false` and `ALLOW_SELF_REGISTRATION=false` are baked into [`Dockerfile`](Dockerfile) so runtime API settings edits and open signups stay disabled on Render.)*
6. Click **Deploy Web Service**.

> **Persistence Note:** Applications, officer decisions, and audit logs are held in memory in this prototype and reset when Render restarts or redeploys the container.

### Local Docker Verification
```bash
docker build -t a2a-loan-verification .
docker run --rm -p 10000:10000 --env-file .env -e PORT=10000 a2a-loan-verification
```
Then open **[http://localhost:10000](http://localhost:10000)** and check **`http://localhost:10000/health/cluster`**.
