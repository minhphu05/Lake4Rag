# Document Parser Comparison Matrix (Lake4Rag, 2026)

This file is the **decision-making cheat sheet**. It compares the nine
parsers researched in `01-...md` through `09-...md` along the dimensions
that actually matter when selecting a default for an Apache 2.0
RAG framework.

---

## 1. License Compatibility with Apache 2.0

| # | Parser | License | Apache 2.0 friendly? | Caveat |
|---|--------|---------|:---:|--------|
| 1 | PyMuPDF (`fitz`) | AGPL-3.0 / Artifex Commercial | NO | AGPL infects users; need commercial license to ship in proprietary SaaS |
| 2 | IBM Docling | MIT (code), MIT/Apache (models) | YES | Some downloaded model weights have their own (permissive) cards |
| 3 | Unstructured (lib) | Apache-2.0 | YES | — |
| 3b | unstructured-client | MIT | YES | — |
| 4 | LlamaParse | Closed-source SaaS (SDK MIT) | YES (SDK) | Service ToS apply |
| 5 | Microsoft MarkItDown | MIT | YES | — |
| 6 | pdfplumber | MIT | YES | — |
| 7 | Apache Tika | Apache-2.0 | YES | Server is Java; downloaded jar is Apache-2.0 |
| 8 | AWS Textract | Closed-source SaaS (boto3 Apache-2.0) | YES (SDK) | Service ToS apply |
| 9 | Azure DocIntel | Closed-source SaaS (SDK MIT) | YES (SDK) | Service ToS apply |

**Conclusion.** Only **PyMuPDF** has a license problem for a default
install. Everything else can ship safely under Lake4Rag's Apache 2.0.

---

## 2. Pure Python? (no Java, no C/C++ to compile)

| # | Parser | Pure Python? | Native deps |
|---|--------|:---:|-------------|
| 1 | PyMuPDF | NO | C lib (MuPDF), shipped as wheel |
| 2 | Docling | NO | PyTorch (C++ / CUDA), opencv |
| 3 | Unstructured | partial | libmagic, optional Tesseract / detectron2 |
| 4 | LlamaParse | YES (client only) | — |
| 5 | MarkItDown | YES | — (extras may add Whisper / Tesseract) |
| 6 | pdfplumber | YES | — |
| 7 | Tika | NO | JVM (Java 11+) |
| 8 | Textract (boto3) | YES (client only) | — |
| 9 | Azure DocIntel (SDK) | YES (client only) | — |

**Lightest pure-Python winners**: MarkItDown, pdfplumber, LlamaParse SDK,
boto3, Azure SDK.

---

## 3. Install Footprint (essentials only)

| # | Parser | Wheel size | Disk after install | RAM at runtime |
|---|--------|-----------:|-------------------:|---------------:|
| 1 | PyMuPDF | ~22 MB | ~30 MB | ~80 MB |
| 2 | Docling | small | **~3 GB** (incl. PyTorch + models) | 1.5 – 4 GB |
| 2b | Docling-slim | small | ~150 MB | ~300 MB |
| 3 | Unstructured (basic) | ~5 MB | ~12 MB | ~50 MB |
| 3 | Unstructured `[pdf]` | ~10 MB | ~700 MB | 200 MB |
| 3 | Unstructured `[all-docs]` | small | **~3.5 GB** | 1+ GB |
| 4 | LlamaParse SDK | ~5 MB | ~10 MB | ~30 MB |
| 5 | MarkItDown (base) | ~6 MB | ~6 MB | ~30 MB |
| 5 | MarkItDown `[pdf,docx,pptx,xlsx]` | small | **~75 MB** | ~150 MB |
| 5 | MarkItDown `[all]` (with Whisper) | small | ~1.1 GB | ~600 MB |
| 6 | pdfplumber | ~1.5 MB | ~25 MB | ~60 MB |
| 7 | Tika (server jar) | — | ~300 MB jar + JVM | 1–2 GB |
| 8 | boto3 (Textract) | small | ~80 MB (boto3 + botocore) | ~80 MB |
| 9 | azure-ai-documentintelligence | small | ~30 MB | ~50 MB |

For a Lake4Rag default install we want **< 100 MB total**. Only
`pdfplumber`, `MarkItDown` (with practical extras), `LlamaParse SDK`,
`Azure DocIntel SDK`, and base `Unstructured` qualify.

---

## 4. Speed (PDF text extraction, M3 Pro CPU, single thread)

| # | Parser | Pages / sec | Mean ms / page |
|---|--------|------------:|---------------:|
| 1 | PyMuPDF | **~217** | 4.6 |
| pypdfium2 | (Apache alternative) | ~166 | 6.0 |
| pypdf | — | ~71 | 14 |
| 5 | MarkItDown (PDF) | ~25 (uses pdfminer) | 40 |
| 6 | pdfplumber | ~24 | 41 |
| 3 | Unstructured `fast` | ~25 | 40 |
| 3 | Unstructured `hi_res` | ~0.3 | 3 000 |
| 7 | Tika (PDF) | ~30 | 33 |
| 2 | Docling (CPU) | ~1.3 | 760 |
| 2 | Docling (L4 GPU) | ~8.8 | 114 |

Cloud parsers are dominated by network round-trip and async polling;
real-world numbers are 1–5 s / page including roundtrip.

---

## 5. Layout Quality (1-5)

| # | Parser | Single-col | Multi-col | Tables | Formulas | Headings |
|---|--------|:---:|:---:|:---:|:---:|:---:|
| 1 | PyMuPDF | 5 | 4 | 3 | 1 | 3 |
| 2 | Docling | 5 | 5 | 5 | 5 | 5 |
| 3 | Unstructured `hi_res` | 5 | 4 | 4 | 2 | 4 |
| 4 | LlamaParse `agentic+` | 5 | 5 | 5 | 5 | 5 |
| 5 | MarkItDown | 4 | 2 | 2 | 1 | 4 |
| 6 | pdfplumber | 3 | 3 | **5** | 1 | 2 |
| 7 | Tika | 4 | 3 | 2 | 1 | 3 |
| 8 | Textract `LAYOUT` | 5 | 4 | 5 | 1 | 4 |
| 9 | Azure DocIntel `layout` | 5 | 5 | 5 | 3 | 5 |

---

## 6. Table Extraction (TEDS / qualitative, 2026)

| # | Parser | Score | Notes |
|---|--------|------:|-------|
| 6 | pdfplumber (financial corpus, PDFbench) | **93.4 %** | OSS table king |
| 2 | Docling (opendataloader-bench)          | 88.7 % | Best general-purpose OSS |
| 4 | LlamaParse `agentic_plus`               | ~92 %  | Closed cloud SOTA |
| 8 | AWS Textract `TABLES`                   | ~90 % | Excellent for English |
| 9 | Azure DocIntel `prebuilt-layout`         | ~91 % | Multi-language including VI |
| 1 | PyMuPDF `find_tables()`                 | ~80 % | Good on grid lines |
| 3 | Unstructured `hi_res`                   | 58.8 % | Mixed |
| 5 | MarkItDown                              | n/a   | No structured table extraction |
| 7 | Tika                                    | n/a   | Tables flatten to text |

---

## 7. OCR Support (built-in or natural)

| # | Parser | OCR built-in? | Engine |
|---|--------|:---:|--------|
| 1 | PyMuPDF | via Tesseract bridge | Tesseract |
| 2 | Docling | YES | EasyOCR / Tesseract / RapidOCR / kserve-triton |
| 3 | Unstructured | YES (with `[image]` + `[local-inference]`) | Tesseract |
| 4 | LlamaParse | YES (cloud) | proprietary |
| 5 | MarkItDown | via Azure DocIntel extra or Whisper for audio | external |
| 6 | pdfplumber | NO | none |
| 7 | Tika | YES (with `-full` Docker image) | Tesseract |
| 8 | Textract | YES (cloud) | proprietary |
| 9 | Azure DocIntel | YES (cloud, 150+ scripts) | proprietary |

---

## 8. Cloud / Local

| # | Parser | Local | Cloud | On-prem container option |
|---|--------|:---:|:---:|:---:|
| 1 | PyMuPDF | YES | — | — |
| 2 | Docling | YES | — | — |
| 3 | Unstructured | YES | YES (Unstructured Platform) | YES |
| 4 | LlamaParse | — | YES | NO |
| 5 | MarkItDown | YES | — | — |
| 6 | pdfplumber | YES | — | — |
| 7 | Tika | YES (Docker) | — | YES |
| 8 | AWS Textract | — | YES | NO |
| 9 | Azure DocIntel | — | YES | YES (Read container, enterprise) |

---

## 9. Cost per 1 000 Pages (rough, 2026)

| # | Parser | Local | Cloud |
|---|--------|------:|------:|
| 1 | PyMuPDF | $0 (compute only) | — |
| 2 | Docling | $0 + GPU compute (~$0.05 on L4) | — |
| 3 | Unstructured (OSS) | $0 + compute | API: $1 – $20 per 1 000 |
| 4 | LlamaParse | — | $1.25 (fast) – $56 (agentic+) |
| 5 | MarkItDown | $0 (+ optional Whisper) | — |
| 6 | pdfplumber | $0 | — |
| 7 | Tika | $0 + JVM compute | — |
| 8 | AWS Textract | — | $1.50 (text) – $15 (forms+tables) |
| 9 | Azure DocIntel | — | $1.50 (read) – $10 (layout) |

---

## 10. Format Coverage

| # | Parser | PDF | DOCX | PPTX | XLSX | HTML | Email | Image | Audio | Other |
|---|--------|:---:|:----:|:----:|:----:|:----:|:-----:|:-----:|:-----:|------|
| 1 | PyMuPDF | YES | NO | NO | NO | NO | NO | render only | NO | EPUB, XPS |
| 2 | Docling | YES | YES | YES | YES | YES | partial | YES (OCR) | YES Whisper | AsciiDoc, USPTO XML |
| 3 | Unstructured | YES | YES | YES | YES | YES | YES | YES | NO | ePub, MD, RTF, ODT, code |
| 4 | LlamaParse | YES | YES | YES | YES | YES | partial | YES | YES | 130+ formats |
| 5 | MarkItDown | YES | YES | YES | YES | YES | YES MSG | EXIF | YES (extra) | ZIP, IPYNB, YouTube, Wiki |
| 6 | pdfplumber | YES | NO | NO | NO | NO | NO | render only | NO | — |
| 7 | Tika | YES | YES | YES | YES | YES | YES EML/MBOX/MSG | YES (with OCR) | YES ID3 metadata | **1 600+ formats** |
| 8 | Textract | YES | NO | NO | NO | NO | NO | YES | NO | — |
| 9 | Azure DocIntel | YES | YES | YES | YES | YES | NO | YES | NO | — |

---

## 11. Apache 2.0 Compatibility & Lake4Rag-Default Recommendation

| # | Parser | Apache 2.0 OK? | Lake4Rag default? |
|---|--------|:--:|--------------------|
| 1 | PyMuPDF | NO | **No** (opt-in `lake4rag[pdf]` with prominent AGPL warning) |
| 2 | Docling | YES | **No** (too heavy; opt-in `lake4rag[docling]`) |
| 3 | Unstructured | YES | **No** (opt-in `lake4rag[unstructured]`) |
| 4 | LlamaParse | YES (SDK) | **No** (opt-in `lake4rag[llamaparse]`, paid) |
| 5 | MarkItDown | YES | **YES — recommended default** |
| 6 | pdfplumber | YES | **Optional default** alongside MarkItDown for table-heavy users |
| 7 | Tika | YES | **No** (Java requirement; opt-in `lake4rag[tika]`) |
| 8 | AWS Textract | YES (SDK) | **No** (opt-in `lake4rag[textract]`) |
| 9 | Azure DocIntel | YES (SDK) | **No** (opt-in `lake4rag[azure-docintel]`) |

---

## 12. The "When to Pick Which" Matrix

| Your situation | Pick this parser |
|----------------|------------------|
| First-time user wants a one-line install that "works on most files" | **MarkItDown** |
| Need fastest possible PDF text extraction at any cost | **PyMuPDF** (accept AGPL or buy commercial license) |
| Need fast PDF text extraction *and* an Apache-friendly license | **pypdfium2** (covered briefly in `01-...md`) |
| Need best open-source layout + tables + formulas | **Docling** |
| Need best cloud-quality on hard scans, willing to pay | **LlamaParse** (`agentic_plus`) |
| Need element-level granularity for chunking heuristics | **Unstructured** |
| Need to extract tables from financial PDFs locally | **pdfplumber** |
| Need "anything goes" on 100+ formats including emails / archives | **Tika** |
| US-centric, on AWS, lots of forms / receipts / IDs | **AWS Textract** |
| Vietnamese-heavy corpus, on-prem option needed | **Azure DocIntel** |
| Air-gapped, Apache-only stack, mixed Office docs | **MarkItDown + Tika** (sidecar) |

---

## 13. Recommended Lake4Rag Packaging

```toml
[project.optional-dependencies]
# === Defaults (recommended via README's quickstart) ===
default          = ["markitdown[pdf,docx,pptx,xlsx,outlook]>=0.1.5,<0.2"]

# === Single-format extras ===
markitdown       = ["markitdown[pdf,docx,pptx,xlsx,outlook]>=0.1.5,<0.2"]
markitdown-min   = ["markitdown>=0.1.5,<0.2"]
markitdown-all   = ["markitdown[all]>=0.1.5,<0.2"]
pdfplumber       = ["pdfplumber>=0.11.9,<0.12"]
pdf-apache       = ["pypdfium2>=5.0,<6.0", "pdfminer.six>=20240706"]

# === Heavy / opt-in parsers ===
pdf              = ["pymupdf>=1.26,<2.0"]                # AGPL — see docs!
docling          = ["docling>=2.90,<3.0"]
docling-slim     = ["docling[slim]>=2.92,<3.0"]
unstructured     = ["unstructured[md,docx,pptx]>=0.22,<1.0"]
unstructured-pdf = ["unstructured[pdf,image,local-inference]>=0.22,<1.0"]
tika             = ["tika-client>=0.11,<1.0"]

# === Cloud parsers ===
llamaparse       = ["llama-cloud>=0.1,<1.0", "tenacity>=8.0"]
textract         = ["boto3>=1.34,<2.0"]
azure-docintel   = ["azure-ai-documentintelligence>=1.0,<2.0", "azure-identity>=1.16,<2.0"]
```

This layout means a hobbyist can just do `pip install lake4rag[default]`
and immediately ingest a directory of mixed PDF/DOCX/PPTX/HTML files,
with no AGPL surprises.

---

## 14. Sources

All numbers in this matrix are drawn from the per-parser research files
`01-...md` through `09-...md`. Anchor benchmarks:

- **opendataloader-bench (2026)** — <https://www.opendataloader.org/docs/benchmark>
- **PDFbench (Applied AI)** — <https://www.applied-ai.com/open-source/pdfbench/>
- **PDF Oxide PyMuPDF vs pypdf** — <https://pdf.oxide.fyi/docs/comparison/pymupdf-vs-pypdf>
- **Docling production guide** — <https://iterathon.tech/blog/docling-production-deployment-guide-2026>
- **Azure DocIntel language support** — <https://learn.microsoft.com/azure/ai-services/document-intelligence/language-support/ocr?view=doc-intel-4.0.0>
- **AWS Textract pricing** — <https://aws.amazon.com/textract/pricing/>
- **LlamaParse pricing** — <https://developers.llamaindex.ai/llamaparse/general/pricing/>
