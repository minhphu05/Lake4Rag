# Azure AI Document Intelligence — Microsoft's Managed Document Parser

> **TL;DR.** Azure AI Document Intelligence (the service formerly known
> as **Azure Form Recognizer**) is Microsoft's managed document-AI
> service. It is currently **GA on the v4.0 (2024-11-30) API** with the
> `azure-ai-documentintelligence` Python SDK. Strengths: excellent layout
> + tables, **first-class Vietnamese support**, prebuilt models for
> invoices/receipts/IDs/W-2s, and custom-model training. For Lake4Rag,
> this is the **best cloud option for Vietnamese documents** and the
> right choice when teams already live on Azure.

- **Service**: <https://azure.microsoft.com/products/ai-services/ai-document-intelligence>
- **Docs**: <https://learn.microsoft.com/azure/ai-services/document-intelligence/>
- **SDK (Python)**: <https://learn.microsoft.com/python/api/overview/azure/ai-documentintelligence-readme>
- **Latest Python SDK**: **`azure-ai-documentintelligence` 1.0.2** (GA, supports REST API `2024-11-30`)
- **License**: Closed-source SaaS; client SDK is **MIT**
- **Auth**: Endpoint + API key, or Azure AD / managed identity
- **Vietnamese OCR**: Supported on Read & Custom (`vi`) since 2024

---

## 1. Why Azure DocIntel Is Different

Three things make it stand out:

1. **Multilingual OCR done right.** The `prebuilt-read` model auto-
   detects language and supports **150+ scripts**, including a strong
   Vietnamese OCR engine. Where AWS Textract is essentially Latin-only,
   Azure handles Vietnamese, Thai, Arabic, Persian, CJK, Devanagari,
   Hebrew, and more.

2. **Layout API.** The `prebuilt-layout` model returns tables, paragraphs,
   selection marks, sections, **reading order**, and **figures with
   captions** in one shot — close to Docling-quality on prose, with
   cloud-managed ops.

3. **Custom models.** You can fine-tune both extraction templates
   ("custom template") and full neural models ("custom neural") on as
   few as **5 labelled samples**. This is the killer feature for
   industries with non-standard form layouts (Vietnamese banking forms,
   for instance).

---

## 2. Prebuilt Models

| Model                  | Purpose | Notes |
|------------------------|---------|-------|
| `prebuilt-read`        | OCR text + language detection | Cheapest; the foundation |
| `prebuilt-layout`      | Read + tables + structure + figures + reading order | RAG sweet spot |
| `prebuilt-invoice`     | Invoices (line items, totals, vendor info) | International |
| `prebuilt-receipt`     | Receipts | International |
| `prebuilt-businessCard`| Business cards | International |
| `prebuilt-idDocument`  | Passports, driving licenses, IDs | 100+ countries |
| `prebuilt-tax.us.w2`   | US W-2 tax form | US-specific |
| `prebuilt-tax.us.1099` | US 1099 tax form | US-specific |
| `prebuilt-tax.us.1098` | US 1098 forms | US-specific |
| `prebuilt-tax.us.1040` | US 1040 returns | US-specific |
| `prebuilt-healthInsuranceCard.us` | US health-insurance cards | US-specific |
| `prebuilt-marriageCertificate.us` | US marriage certificates | US-specific |
| `prebuilt-mortgage.us.*` | US mortgage forms (1003/1008/CD) | US-specific |
| `prebuilt-bankStatement.us` | US bank statements | US-specific |
| `prebuilt-bankCheck.us` | US checks | US-specific |
| `prebuilt-paystub.us`  | US pay stubs | US-specific |
| `prebuilt-contract`    | Generic contracts | International |

For Lake4Rag-style RAG, the workhorse is **`prebuilt-layout`** —
it gives you everything you need to produce a rich Markdown document
without paying for application-specific extraction.

---

## 3. Vietnamese Language Support

This is the single biggest reason a Vietnamese team would pick Azure
over AWS Textract.

From the official OCR language support docs:

> **Read & Layout (printed)**: Vietnamese (`vi`) supported
> **Read (handwritten)**: Vietnamese not supported (Latin handwritten only)
> **Custom neural (printed and handwritten)**: Vietnamese (`vi`) supported

Practical guidance:

- For digital-born Vietnamese PDFs, just use `prebuilt-layout`.
- For scanned Vietnamese government / banking documents, use
  `prebuilt-layout` and accept the standard Latin handwriting limitation,
  or fine-tune a `custom-neural` model on your corpus.
- Auto-detect works well; you don't have to pass a language hint.

---

## 4. Pricing (US, 2026 — illustrative; check the official page for your region)

Pay-as-you-go (per 1 000 pages):

| Tier         | Read | Layout | Prebuilt (invoice/receipt/etc.) | Custom |
|--------------|-----:|-------:|---------------------------------:|-------:|
| Tier 1 (first 1M pages / month) | $1.50 | $10  | $10 | $50 |
| Tier 2 (next pages)             | $0.60 | $7   | $7  | $40 |

There is also a **commitment tier** for high volume that drops these
substantially. A free tier (`F0`) exists for development: 500 pages /
month at no cost.

For RAG corpora the layout model dominates the bill; budget for
**$10 / 1 000 pages** at small scale.

---

## 5. Code Example: Lake4Rag AzureDocIntelligenceParser

```python
from __future__ import annotations

import os
from pathlib import Path
import polars as pl

from lake4rag.parsers.base import BaseParser


class AzureDocIntelligenceParser(BaseParser):
    """Azure AI Document Intelligence parser (formerly Form Recognizer).

    Uses the GA SDK `azure-ai-documentintelligence` (>=1.0).

    Args:
        endpoint:   Endpoint URL (or env AZURE_DOC_INTEL_ENDPOINT).
        api_key:    API key (or env AZURE_DOC_INTEL_KEY). Use Azure AD
                    by leaving both unset and supplying credential=...
        model_id:   Prebuilt or custom model ID. Default 'prebuilt-layout'.
        credential: Optional Azure credential (e.g. DefaultAzureCredential()).
        output_md:  If True, return the layout's Markdown (cleanest for RAG).
    """

    name = "azure_doc_intel"

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        model_id: str = "prebuilt-layout",
        credential=None,
        output_md: bool = True,
    ) -> None:
        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential
        except ImportError as e:
            raise ImportError(
                "AzureDocIntelligenceParser requires "
                "'azure-ai-documentintelligence'. "
                "Install with: pip install 'lake4rag[azure-docintel]'"
            ) from e

        endpoint = endpoint or os.environ["AZURE_DOC_INTEL_ENDPOINT"]
        if credential is None:
            api_key = api_key or os.environ["AZURE_DOC_INTEL_KEY"]
            credential = AzureKeyCredential(api_key)

        self._client = DocumentIntelligenceClient(endpoint=endpoint, credential=credential)
        self._model_id = model_id
        self._output_md = output_md

    def parse(self, file_path: str) -> pl.DataFrame:
        from azure.ai.documentintelligence.models import (
            AnalyzeDocumentRequest,
            ContentFormat,
        )

        path = Path(file_path)
        with path.open("rb") as fh:
            payload = fh.read()

        poller = self._client.begin_analyze_document(
            model_id=self._model_id,
            body=AnalyzeDocumentRequest(bytes_source=payload),
            output_content_format=ContentFormat.MARKDOWN if self._output_md else ContentFormat.TEXT,
        )
        result = poller.result()

        text = result.content or ""
        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": _content_type(path),
            "engine": "azure-doc-intel",
            "model_id": self._model_id,
            "api_version": "2024-11-30",
            "page_count": len(result.pages or []),
            "table_count": len(result.tables or []),
            "languages": [str(l.locale) for l in (result.languages or [])],
            "size_bytes": path.stat().st_size,
        }

        df = pl.DataFrame(
            {
                "doc_id": [str(path)],
                "raw_text": [text],
                "metadata": [self._encode_meta(meta)],
            },
            schema=self.OUTPUT_SCHEMA,
        )
        return self._validate(df)


def _content_type(path: Path) -> str:
    return {
        ".pdf":  "application/pdf",
        ".png":  "image/png",
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    }.get(path.suffix.lower(), "application/octet-stream")
```

### Pretty key-value extraction (for invoices)

```python
poller = client.begin_analyze_document(
    model_id="prebuilt-invoice",
    body=AnalyzeDocumentRequest(bytes_source=pdf_bytes),
)
result = poller.result()
for inv in result.documents or []:
    fields = inv.fields or {}
    print("Vendor:", fields["VendorName"].value_string)
    print("Total:",  fields["InvoiceTotal"].value_currency)
    for item in fields.get("Items", {}).value_array or []:
        print(" -", item.value_object["Description"].value_string,
              item.value_object["Amount"].value_currency)
```

### Async variant

```python
from azure.ai.documentintelligence.aio import DocumentIntelligenceClient as AsyncClient
import asyncio

async def parse_async(path: str):
    async with AsyncClient(endpoint=ep, credential=cred) as client:
        with open(path, "rb") as fh:
            poller = await client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=AnalyzeDocumentRequest(bytes_source=fh.read()),
            )
        result = await poller.result()
        return result.content
```

---

## 6. Quality Highlights

| Document type                  | Quality (1-5) | Notes |
|--------------------------------|--------------:|-------|
| Born-digital PDF (any language) | 5 | Best-in-class layout |
| Vietnamese government PDF        | 5 | Read model handles diacritics correctly |
| Scanned invoice (multi-language) | 5 | `prebuilt-invoice` is excellent |
| Hand-drawn diagrams              | 2 | Not supported |
| US W-2 / 1099 forms              | 5 | Dedicated prebuilt models |
| ID cards / passports             | 5 | International coverage |
| Math-heavy paper (LaTeX)         | 3 | Equations preserved as images |

---

## 7. Compliance & Deployment

- **Data residency**: choose any of 50+ Azure regions.
- **Container deployment**: the Read model is available as a Docker
  container for **disconnected / air-gapped** use (limited to specific
  enterprise plans).
- **Compliance**: HIPAA, ISO 27001/27017/27018/27701, SOC 1/2/3,
  FedRAMP High, GDPR-ready.
- **Private endpoints / VNet** integration.

The container option is *unique among cloud document parsers* and a
strong reason to pick Azure for regulated industries.

---

## 8. When to Use Azure DocIntel

**Use it when**:

- You ingest **Vietnamese** or other non-Latin documents.
- You need a *managed* layout/tables service with a Markdown export.
- You're already on Azure (or your customer requires it).
- You need an air-gapped option (Read container).
- You need US-specific prebuilt forms (W-2, 1099, mortgage docs).

**Skip it when**:

- You're not on Azure and have no preference for a Microsoft stack.
- You're cost-constrained on huge volumes (Docling is free).
- You only have English born-digital PDFs (PyMuPDF is sufficient).

---

## 9. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
azure-docintel = [
    "azure-ai-documentintelligence>=1.0,<2.0",
    "azure-identity>=1.16,<2.0",
]
```

Document required environment variables:

```bash
export AZURE_DOC_INTEL_ENDPOINT="https://<your-resource>.cognitiveservices.azure.com/"
export AZURE_DOC_INTEL_KEY="<your-key>"
# OR use Azure AD
export AZURE_CLIENT_ID="..."
export AZURE_TENANT_ID="..."
```

---

## 10. Vietnamese-Focused Recipe

For a Vietnamese-language Lake4Rag pipeline, the following pattern
typically wins:

```python
from lake4rag.parsers.contrib.azure_docintel import AzureDocIntelligenceParser
from lake4rag.parsers.text import SimpleTextParser
from lake4rag.parsers import AutoParser

parser = AutoParser(parsers=[
    SimpleTextParser(),
    AzureDocIntelligenceParser(model_id="prebuilt-layout", output_md=True),
])
df = parser.parse("hop_dong.pdf")
```

The Markdown output preserves Vietnamese diacritics (`á ă â ê ô ơ ư
đ`) correctly because the underlying Read model uses Unicode end-to-end.
Be sure your downstream chunker also operates in Unicode (Lake4Rag's
default chunkers do).

---

## 11. Sources

1. Service overview — <https://azure.microsoft.com/products/ai-services/ai-document-intelligence>
2. Python SDK README — <https://learn.microsoft.com/python/api/overview/azure/ai-documentintelligence-readme>
3. What's new in DocIntel — <https://learn.microsoft.com/azure/ai-services/document-intelligence/whats-new?view=doc-intel-4.0.0>
4. Read & Layout language support — <https://learn.microsoft.com/azure/ai-services/document-intelligence/language-support/ocr?view=doc-intel-4.0.0>
5. Custom-model language support — <https://learn.microsoft.com/azure/ai-services/document-intelligence/language-support/custom?view=doc-intel-4.0.0>
6. Pricing — <https://azure.microsoft.com/pricing/details/ai-document-intelligence/>
7. Read model details — <https://learn.microsoft.com/azure/ai-services/document-intelligence/prebuilt/read?view=doc-intel-4.0.0>
8. Container deployment — <https://learn.microsoft.com/azure/ai-services/document-intelligence/containers/disconnected>
