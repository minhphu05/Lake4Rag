# AWS Textract — Best-in-Class Cloud OCR for Forms & Receipts

> **TL;DR.** AWS Textract is Amazon's managed document-AI service. It is
> the **best cloud option for forms, invoices, receipts, and ID cards**
> thanks to dedicated APIs (`AnalyzeExpense`, `AnalyzeID`,
> `AnalyzeDocument`) that emit clean key-value pairs. Pricing is per page;
> the cheapest tier (`DetectDocumentText`) is **$1.50 / 1 000 pages**, the
> richest (`AnalyzeDocument` with all features) is **$15 / 1 000 pages**.
> For Lake4Rag this is a textbook BYOP: a tiny `boto3`-based parser that
> users opt into.

- **Service**: <https://aws.amazon.com/textract/>
- **API reference (boto3)**: <https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/textract.html>
- **Pricing (2026)**: <https://aws.amazon.com/textract/pricing/>
- **SDK**: `boto3` (any version) + optional helper `amazon-textract-textractor`
- **License**: Closed-source SaaS; client SDKs are Apache 2.0
- **IAM permissions**: `textract:DetectDocumentText`, `textract:AnalyzeDocument`, `textract:StartDocumentAnalysis`, `textract:GetDocumentAnalysis`

---

## 1. Strengths

Textract excels at:

| Use case | Why Textract |
|----------|--------------|
| **Receipts** (`AnalyzeExpense`) | Built-in line-item extraction (vendor, date, total, tax) |
| **ID cards & passports** (`AnalyzeID`) | Pre-trained for driving licenses, passports |
| **Forms** (`AnalyzeDocument FORMS`) | Extracts key-value pairs as a graph |
| **Tables** (`AnalyzeDocument TABLES`) | Cell-level structure with merged cells |
| **Handwriting** | Surprisingly good for English |
| **Signatures** (`SIGNATURES` feature) | Detects presence and location |
| **Layout** (`LAYOUT` feature, 2024+) | Reading order, paragraphs, headers |
| **Queries** (`QUERIES` feature) | Ask "What is the invoice number?" — get the value |

For RAG ingestion on financial / HR / healthcare documents, Textract +
LLM Q&A is hard to beat in terms of out-of-the-box value.

---

## 2. Pricing (US East, 2026)

| API                                | Price per 1 000 pages |
|------------------------------------|----------------------:|
| `DetectDocumentText`               | **$1.50** |
| `AnalyzeDocument` — Forms          | $5.00  |
| `AnalyzeDocument` — Tables         | $5.00  |
| `AnalyzeDocument` — Forms+Tables   | $15.00 |
| `AnalyzeDocument` — Layout         | $5.00  |
| `AnalyzeDocument` — Queries        | $15.00 (per page, +$5 per 100 queries) |
| `AnalyzeDocument` — Signatures     | $0.35  |
| `AnalyzeExpense` (receipts)        | **$10.00** |
| `AnalyzeID` (IDs / passports)      | $25.00 (first 100 K), $7.50 above |

**Free tier**: New AWS accounts get 100 pages / month for
`AnalyzeDocument` (forms, tables, layout) for **3 months**.

**Tip**: If you only need text, use `DetectDocumentText` — it is 10×
cheaper than `AnalyzeDocument`, and for plain prose PDFs the quality
is identical.

---

## 3. Synchronous vs Asynchronous APIs

| Mode | Max input size | Max pages | Latency |
|------|---------------:|----------:|---------|
| **Sync**  (`detect_document_text`, `analyze_document`) | 5 MB / 10 MB | 1-page only for image; up to 11 for PDF | seconds |
| **Async** (`start_document_text_detection`, `start_document_analysis`) | 500 MB | 3 000 | minutes |

For Lake4Rag's batch-style ingestion the async path is the right
default. It uses an S3 input + an SNS notification topic when the job
finishes.

---

## 4. Code Example: Lake4Rag TextractParser (sync, single PDF)

```python
from __future__ import annotations

import os
from pathlib import Path
import polars as pl

from lake4rag.parsers.base import BaseParser


class TextractParser(BaseParser):
    """Cloud parser via AWS Textract.

    Uses the synchronous `analyze_document` (or `detect_document_text`)
    API. For PDFs > 11 pages, see TextractAsyncParser below.

    Args:
        feature_types: List of features to extract.
                       Subset of {"FORMS", "TABLES", "LAYOUT", "SIGNATURES"}.
                       Empty list -> use detect_document_text (cheapest).
        region_name:   AWS region; falls back to AWS_REGION / boto3 default.
    """

    name = "textract"

    def __init__(
        self,
        *,
        feature_types: list[str] | None = None,
        region_name: str | None = None,
    ) -> None:
        try:
            import boto3  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "TextractParser requires 'boto3'. "
                "Install with: pip install 'lake4rag[textract]'"
            ) from e

        import boto3
        self._client = boto3.client(
            "textract", region_name=region_name or os.environ.get("AWS_REGION")
        )
        self.feature_types = feature_types or []

    def parse(self, file_path: str) -> pl.DataFrame:
        path = Path(file_path)
        with path.open("rb") as fh:
            payload = fh.read()

        if self.feature_types:
            resp = self._client.analyze_document(
                Document={"Bytes": payload},
                FeatureTypes=self.feature_types,
            )
        else:
            resp = self._client.detect_document_text(Document={"Bytes": payload})

        text = self._reconstruct_text(resp)

        meta = {
            "parser": self.name,
            "source_path": str(path),
            "content_type": _content_type(path),
            "engine": "aws-textract",
            "feature_types": self.feature_types,
            "block_count": len(resp.get("Blocks", [])),
            "size_bytes": path.stat().st_size,
            "model_version": resp.get("DocumentMetadata", {}).get("Pages"),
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

    @staticmethod
    def _reconstruct_text(resp: dict) -> str:
        lines = [b["Text"] for b in resp.get("Blocks", []) if b["BlockType"] == "LINE"]
        return "\n".join(lines)


def _content_type(path: Path) -> str:
    return {
        ".pdf":  "application/pdf",
        ".png":  "image/png",
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
    }.get(path.suffix.lower(), "application/octet-stream")
```

### Async variant for large PDFs

```python
import time
import boto3

textract = boto3.client("textract")
s3_bucket = "my-rag-staging"
s3_key = "incoming/big-report.pdf"

job = textract.start_document_text_detection(
    DocumentLocation={"S3Object": {"Bucket": s3_bucket, "Name": s3_key}}
)
job_id = job["JobId"]

while True:
    r = textract.get_document_text_detection(JobId=job_id)
    status = r["JobStatus"]
    if status in {"SUCCEEDED", "FAILED"}:
        break
    time.sleep(5.0)

if status != "SUCCEEDED":
    raise RuntimeError(f"Textract job failed: {status}")

text_parts = []
while True:
    text_parts.extend(b["Text"] for b in r["Blocks"] if b["BlockType"] == "LINE")
    next_token = r.get("NextToken")
    if not next_token:
        break
    r = textract.get_document_text_detection(JobId=job_id, NextToken=next_token)

print("\n".join(text_parts)[:500])
```

### Pretty-printing forms (key/value pairs)

The `amazon-textract-textractor` helper library makes this much nicer:

```bash
pip install amazon-textract-textractor
```

```python
from textractor import Textractor
from textractor.data.constants import TextractFeatures

extractor = Textractor(profile_name="default")
doc = extractor.analyze_document(
    file_source="invoice.pdf",
    features=[TextractFeatures.FORMS, TextractFeatures.TABLES],
)
print(doc.text)
print(doc.key_values)
print(doc.tables[0].to_pandas())
```

---

## 5. Quality

In independent tests Textract is the **best** at:

- US driver licenses, passports, US tax forms (W-2, 1099).
- US receipts (the `AnalyzeExpense` API is purpose-built).
- Bordered tables in Latin scripts.

It is **average** at:

- Multi-language (Latin only — Vietnamese, CJK not officially supported).
- Math-heavy / scientific PDFs.
- Hand-drawn diagrams (no support).

For non-English Vietnamese documents, **Azure Document Intelligence** is
a better cloud choice (see `09-azure-doc-intelligence.md`).

---

## 6. Compliance & Privacy

- **Data residency**: stays in the chosen AWS region.
- **Storage**: documents are not retained after processing.
- **HIPAA-eligible**, **SOC 1/2/3**, **PCI DSS**, **FedRAMP High**.
- **VPC endpoints** available — keeps traffic off the public internet.

---

## 7. When to Use Textract

**Use it when**:

- Your documents are **forms, receipts, IDs**.
- You're already on AWS.
- You need compliance certifications (HIPAA, SOC2).
- You want a managed service so your team doesn't operate ML infra.

**Skip it when**:

- You're cost-constrained at scale (Docling/PyMuPDF are free).
- Your docs are non-English and not in Latin script.
- You need on-prem or air-gapped deployment.
- You're not on AWS (consider Azure DocIntel or Google Document AI).

---

## 8. Lake4Rag Packaging Recommendation

```toml
[project.optional-dependencies]
textract = ["boto3>=1.34,<2.0"]
textract-helpers = [
    "boto3>=1.34,<2.0",
    "amazon-textract-textractor>=1.8,<2.0",
]
```

Document required IAM policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "textract:DetectDocumentText",
        "textract:AnalyzeDocument",
        "textract:AnalyzeExpense",
        "textract:AnalyzeID",
        "textract:StartDocumentTextDetection",
        "textract:StartDocumentAnalysis",
        "textract:GetDocumentTextDetection",
        "textract:GetDocumentAnalysis"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::my-rag-staging/*"
    }
  ]
}
```

---

## 9. Cost-Estimation Helper

```python
def estimate_textract_cost(num_pages: int, *, plan: str = "detect") -> float:
    rates = {
        "detect":       1.50 / 1_000,
        "forms":        5.00 / 1_000,
        "tables":       5.00 / 1_000,
        "forms_tables": 15.00 / 1_000,
        "layout":       5.00 / 1_000,
        "queries":      15.00 / 1_000,
        "expense":     10.00 / 1_000,
        "id_first":    25.00 / 1_000,
    }
    return num_pages * rates[plan]

estimate_textract_cost(50_000, plan="detect")        # $75
estimate_textract_cost(50_000, plan="forms_tables")  # $750
```

---

## 10. Sources

1. Textract homepage — <https://aws.amazon.com/textract/>
2. Pricing — <https://aws.amazon.com/textract/pricing/>
3. FAQs — <https://aws.amazon.com/textract/faqs/>
4. Features — <https://aws.amazon.com/textract/features/>
5. boto3 Textract reference — <https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/textract.html>
6. amazon-textract-textractor — <https://github.com/aws-samples/amazon-textract-textractor>
7. Pricing calculator (3rd-party) — <https://www.buildmvpfast.com/tools/api-pricing-estimator/aws-textract>
