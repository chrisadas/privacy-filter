# privacy-filter — Local PII Detection Test

A local test harness for [openai/privacy-filter](https://huggingface.co/openai/privacy-filter), a sparse MoE token-classification model that detects personally identifiable information (PII) in text.

---

## What it detects

| Label | Description |
|---|---|
| `private_person` | Full names |
| `private_email` | Email addresses |
| `private_phone` | Phone numbers |
| `private_address` | Physical addresses |
| `account_number` | Card/ID/account numbers |
| `private_url` | Personal URLs |
| `private_date` | Dates of birth |
| `secret` | API keys, credentials |

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# 2. Install dependencies (CUDA build for NVIDIA GPUs)
pip install -r requirements.txt
pip install torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124

# 3. Download model weights (~3 GB)
python download_model.py
```

---

## Run

```bash
python test_pii.py
```

---

## Test design

Each language section runs two groups of cases:

- **[cue]** — text with an explicit label hint (e.g. *"My phone number is..."*)
- **[no cue]** — bare or naturally embedded PII with no hints

This separates pattern-matching from genuine contextual understanding.

---

## Findings

### English

| Case | Result |
|---|---|
| Names, emails, phones, addresses, dates, credentials | Detected reliably with and without cues |
| Phone without `(area)` format (`415-867-5309`) | Misclassified as `account_number` |
| Bare 16-digit card number | Near miss — only a `-` separator detected |
| Bare SSN | Caught but labeled `secret` instead of `account_number` |

### Thai

| Case | Result |
|---|---|
| Phone numbers (Thai and international format) | Detected reliably with and without cues |
| Email addresses | Detected, but first few characters clipped due to multi-byte offset bug |
| Thai addresses | Detected reliably; slight boundary bleed on the trailing character |
| Thai national ID (`3-1001-12345-67-8`) | Requires cue word — bare number is missed entirely |
| Thai names | **Requires cue — completely missed without context** |
| Mixed EN+TH text | Strong performance when explicit labels are present |

### Bottom line

The model is production-ready for structured English PII. For Thai, numeric PII (phones, addresses) works well, but **Thai person names are invisible to it** without an explicit label — the most critical gap for Thai-language privacy workflows.

---

## Model specs

- **Architecture:** 8-layer transformer encoder, sparse MoE (128 experts, top-4 routing)
- **Parameters:** 1.5B total, 50M active per forward pass
- **Context window:** 128,000 tokens
- **Precision:** BF16
- **License:** Apache 2.0
