# 04 — Azure OpenAI Embeddings

> **TL;DR for Lake4Rag**: Azure OpenAI Service hosts the **same** `text-embedding-3-large`
> and `text-embedding-3-small` models as OpenAI, but with three key enterprise
> differences: **deployment-based access** (you name your deployment, then call
> by deployment name), **Azure AD / Managed Identity auth** (no API keys in env
> vars), and **regional quotas** (capacity is per-region, per-deployment). Use
> Azure OpenAI when the user is on an Azure-committed enterprise plan, has
> data-residency requirements, or wants Entra ID auth.

**Official docs**: <https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models#embeddings-models>
**Python SDK**: `openai` (same as public OpenAI) via the `AzureOpenAI` client class.
**Authentication**: <https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/managed-identity>

---

## 1. The Azure model

```
┌──────────────────────────────────────────────────────────────────┐
│  Azure Subscription                                              │
│  └─ Resource Group                                               │
│     └─ Azure OpenAI Resource (regional, e.g. "eastus")            │
│        └─ Deployment ("my-embed-3-large", model=text-embedding-3-large)│
│           └─ Endpoint: https://<resource>.openai.azure.com         │
└──────────────────────────────────────────────────────────────────┘
```

Three identifiers you'll need:

1. **Endpoint** — e.g. `https://contoso-openai.openai.azure.com/`
2. **API version** — date string, e.g. `2024-10-21` (latest GA as of 2026-Q1)
3. **Deployment name** — the user-chosen name (e.g. `my-embed-large`)
   maps to the underlying model.

The `model=` parameter in API calls is set to **the deployment name, not the
model name**.

---

## 2. Quick-start with API key (the simple path)

```bash
pip install -U 'openai>=1.55.0'
```

```python
import os
from openai import AzureOpenAI

client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-10-21",
    azure_endpoint="https://contoso-openai.openai.azure.com/",
)

resp = client.embeddings.create(
    model="my-embed-large",      # this is the DEPLOYMENT NAME
    input=["Polars is fast.", "Lake4Rag is stateful."],
    encoding_format="float",
    dimensions=1024,              # truncation works on Azure too
)
print(len(resp.data[0].embedding))   # 1024
```

> The API surface is identical to public OpenAI; only the client class and
> the `model` argument change.

---

## 3. Authentication options

Azure OpenAI supports three auth modes. **Always prefer Entra ID in production.**

### 3.1 API Key (dev only)

```python
from openai import AzureOpenAI
client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_version="2024-10-21",
    azure_endpoint="https://contoso-openai.openai.azure.com/",
)
```

### 3.2 Azure AD (Entra ID) with `DefaultAzureCredential` (recommended)

```bash
pip install azure-identity
```

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI

credential = DefaultAzureCredential()  # tries: env vars → managed identity → CLI → VS Code → browser
token_provider = get_bearer_token_provider(
    credential,
    "https://cognitiveservices.azure.com/.default",
)

client = AzureOpenAI(
    azure_ad_token_provider=token_provider,
    api_version="2024-10-21",
    azure_endpoint="https://contoso-openai.openai.azure.com/",
)
```

The `token_provider` is a **callable** that returns a fresh JWT before each
request — the SDK re-fetches when the token nears expiry (default 5-min skew).
This is the canonical Microsoft-recommended pattern.

### 3.3 Managed Identity (when running on Azure resources)

`DefaultAzureCredential` automatically tries the managed identity in this
priority order:

1. `AZURE_*` env vars (workload identity / service principal)
2. Workload Identity / MSI on AKS, App Service, Function App, Container Apps
3. `az login` (developer)
4. VS Code logged-in user
5. Interactive browser (only with `exclude_interactive_browser_credential=False`)

You **do not** need to change Python code to switch from local-dev to
production — both call `DefaultAzureCredential()`.

#### 3.3.1 Required role assignment

```bash
# On the Azure OpenAI resource:
az role assignment create \
  --assignee-object-id <managed-identity-principal-id> \
  --assignee-principal-type ServicePrincipal \
  --scope /subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.CognitiveServices/accounts/<resource> \
  --role "Cognitive Services OpenAI User"
```

Two relevant roles:

| Role | Permissions |
| --- | --- |
| **Cognitive Services OpenAI User** | Read + call deployments. **Use this for Lake4Rag pipelines.** |
| Cognitive Services OpenAI Contributor | Read/write/create deployments (admin only). |

> Source: <https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/role-based-access-control>

---

## 4. Async support

```python
import asyncio
from openai import AsyncAzureOpenAI
from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider

async def embed_async(texts):
    cred = DefaultAzureCredential()
    token_provider = get_bearer_token_provider(
        cred, "https://cognitiveservices.azure.com/.default"
    )
    client = AsyncAzureOpenAI(
        azure_ad_token_provider=token_provider,
        api_version="2024-10-21",
        azure_endpoint="https://contoso-openai.openai.azure.com/",
    )
    resp = await client.embeddings.create(
        model="my-embed-small",
        input=texts,
        encoding_format="float",
    )
    return [d.embedding for d in resp.data]

vecs = asyncio.run(embed_async(["doc 1", "doc 2"]))
```

Note the **async-flavoured `DefaultAzureCredential`** and `get_bearer_token_provider`
from `azure.identity.aio` — without it the token fetch blocks the event loop.

---

## 5. Quota & capacity

Azure quotas are per-region, per-subscription, per-model-version.

| Resource | Typical default | How to increase |
| --- | ---: | --- |
| `text-embedding-3-small` capacity | 350,000 TPM | Quota request in portal |
| `text-embedding-3-large` capacity | 350,000 TPM | Quota request in portal |
| Deployments per resource | 30 | Hard cap; create another resource |

> Source: <https://learn.microsoft.com/en-us/azure/ai-services/openai/quotas-limits>

The TPM quota maps to the deployment's **Tokens Per Minute** allocation,
which you set when creating the deployment. Lake4Rag respects this via
`AzureOpenAIEmbedder(max_tpm=...)`.

---

## 6. Models available on Azure

| Model deployment supports | Default dim | Configurable dim | Context |
| --- | ---: | ---: | ---: |
| `text-embedding-3-small` | 1536 | 256–1536 | 8,191 |
| `text-embedding-3-large` | 3072 | 256–3072 | 8,191 |
| `text-embedding-ada-002` (legacy) | 1536 | fixed | 8,191 |

> Source: <https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models#embeddings-models>

The **API version** (`2024-10-21` GA as of Q1 2026) determines feature
availability. Older versions don't accept `dimensions=...`.

---

## 7. Pricing

> Source: <https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/>

| Model | Standard /1M tokens | PTU (Provisioned) |
| --- | ---: | --- |
| `text-embedding-3-small` | **$0.02** | Per-deployment hourly rate |
| `text-embedding-3-large` | **$0.13** | Per-deployment hourly rate |
| `text-embedding-ada-002` | **$0.10** | Per-deployment hourly rate |

PTU (Provisioned Throughput Units) gives committed capacity at a flat hourly
rate — useful for steady-state RAG indexing at >1M tokens/hour.

---

## 8. Smart batching for Azure

Same constraints as public OpenAI:
- ≤ 2,048 inputs per call
- ≤ 300,000 tokens summed across inputs per call
- ≤ 8,191 tokens per individual input
- Plus **per-deployment TPM** (you set at deploy time)

```python
from typing import Iterable
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

def smart_batch_for_azure(
    texts: list[str],
    *,
    max_inputs: int = 128,
    max_tokens: int = 250_000,
) -> Iterable[list[str]]:
    cur, cur_tok = [], 0
    for t in texts:
        n = len(_ENC.encode(t, disallowed_special=()))
        if cur and (len(cur) >= max_inputs or cur_tok + n > max_tokens):
            yield cur
            cur, cur_tok = [], 0
        cur.append(t)
        cur_tok += n
    if cur:
        yield cur
```

---

## 9. Retry with Azure-specific errors

Azure surfaces the same exception types as public OpenAI **plus** a few extras:

```python
from openai import (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    BadRequestError,
    AuthenticationError,
)

RETRYABLE = (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    TimeoutError,
    ConnectionError,
)
# DO NOT retry on AuthenticationError (likely expired token, but the credential
# provider re-fetches automatically — retrying here just delays the real failure).
```

The token provider re-fetches on `401 Unauthorized` transparently. If you
see `AuthenticationError` propagated out, the credential itself failed
(e.g. principal not assigned the role), and retrying won't help.

---

## 10. End-to-end working example

```python
from __future__ import annotations
import asyncio
import os
from typing import Iterable

import polars as pl
import tiktoken
from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncAzureOpenAI, APIConnectionError, APITimeoutError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]   # "https://contoso-openai.openai.azure.com/"
DEPLOYMENT = "my-embed-3-small"
API_VERSION = "2024-10-21"
_ENC = tiktoken.get_encoding("cl100k_base")


def smart_batch(texts: list[str], max_inputs=128, max_tokens=250_000) -> Iterable[list[str]]:
    cur, cur_tok = [], 0
    for t in texts:
        n = len(_ENC.encode(t, disallowed_special=()))
        if cur and (len(cur) >= max_inputs or cur_tok + n > max_tokens):
            yield cur
            cur, cur_tok = [], 0
        cur.append(t)
        cur_tok += n
    if cur:
        yield cur


@retry(
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    wait=wait_random_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
async def _embed_one_batch(client, batch):
    resp = await client.embeddings.create(
        model=DEPLOYMENT,
        input=batch,
        encoding_format="float",
    )
    return [d.embedding for d in resp.data]


async def embed_df_azure(df: pl.DataFrame, *, text_col: str = "text") -> pl.DataFrame:
    cred = DefaultAzureCredential()
    tp = get_bearer_token_provider(cred, "https://cognitiveservices.azure.com/.default")
    client = AsyncAzureOpenAI(
        azure_ad_token_provider=tp,
        api_version=API_VERSION,
        azure_endpoint=ENDPOINT,
    )

    texts = df[text_col].to_list()
    batches = list(smart_batch(texts))
    results = await asyncio.gather(*(_embed_one_batch(client, b) for b in batches))
    vecs = [v for r in results for v in r]
    return df.with_columns(pl.Series("vector", vecs))


if __name__ == "__main__":
    df = pl.DataFrame({
        "doc_id": [f"d{i}" for i in range(4)],
        "text": [
            "Azure OpenAI deployments are per-region.",
            "Use DefaultAzureCredential for managed identity auth.",
            "Polars handles batches natively as DataFrames.",
            "Lake4Rag stores Silver chunks in MERGE-INTO tables.",
        ],
    })
    out = asyncio.run(embed_df_azure(df))
    print(out)
    print("dim:", len(out[0, "vector"]))
```

---

## 11. Batch deployment (Azure ML / AI Foundry)

For >100M token backfills, Azure offers **Batch Deployments** through Azure ML
or Foundry. These run async with 24h SLA at the same per-token price (no
50% discount unlike public OpenAI's Batch API):

```python
from azure.ai.ml import MLClient
from azure.ai.ml.entities import BatchEndpoint, BatchDeployment
from azure.identity import DefaultAzureCredential

ml = MLClient(
    credential=DefaultAzureCredential(),
    subscription_id="...",
    resource_group_name="...",
    workspace_name="...",
)

endpoint = ml.batch_endpoints.get("my-embed-batch")
job = ml.batch_endpoints.invoke(
    endpoint_name=endpoint.name,
    deployment_name="text-embedding-3-large",
    inputs={"input_data": "azureml://datastores/.../paths/inputs.jsonl"},
)
ml.jobs.stream(job.name)
```

> Source: <https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-batch-model-openai-embeddings>

Lake4Rag's `OpenAIEmbedder(provider="azure", batch_mode="ml-batch")` would
wrap this for very-large pipelines.

---

## 12. Suitability for Lake4Rag

1. **Use Azure OpenAI when** the user requires data residency (e.g.
   `swedencentral`, `francecentral`), runs on Azure infra with Entra ID,
   or has Azure committed-spend.
2. **Default deployment**: `text-embedding-3-small` with `dimensions=1024`.
3. **Auth**: Always Entra ID via `DefaultAzureCredential` for production;
   API key only for local dev.
4. **Quota planning**: Pre-deploy with the TPM you need — quota changes
   take 5–60 minutes to propagate.

---

## 13. Sample `AzureOpenAIEmbedder` class

```python
from __future__ import annotations
import os
from typing import Any

from openai import AsyncAzureOpenAI, AzureOpenAI, APIConnectionError, APITimeoutError, RateLimitError

_AZURE_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}
_AZURE_PRICE = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}


class AzureOpenAIEmbedder:
    name = "azure_openai"
    RETRYABLE_EXCEPTIONS = (RateLimitError, APIConnectionError, APITimeoutError, TimeoutError, ConnectionError)

    def __init__(
        self,
        *,
        deployment: str,
        endpoint: str | None = None,
        api_key: str | None = None,
        api_version: str = "2024-10-21",
        use_ad_auth: bool = True,
        underlying_model: str = "text-embedding-3-small",
        batch_size: int = 128,
        max_retries: int = 5,
        dim: int | None = None,
    ) -> None:
        endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        if not endpoint:
            raise ValueError("Azure OpenAI endpoint not provided.")
        self.deployment = deployment
        self.underlying_model = underlying_model
        self.dim = dim or _AZURE_DIMS.get(underlying_model, 0)
        self.PRICE_PER_1M_TOKENS_USD = _AZURE_PRICE.get(underlying_model, 0.0)
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._truncate_dim = dim if dim and underlying_model.startswith("text-embedding-3") else None

        if use_ad_auth:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
            from azure.identity.aio import DefaultAzureCredential as AsyncDefaultCred
            from azure.identity.aio import get_bearer_token_provider as async_get_tp

            tp = get_bearer_token_provider(
                DefaultAzureCredential(),
                "https://cognitiveservices.azure.com/.default",
            )
            atp = async_get_tp(
                AsyncDefaultCred(),
                "https://cognitiveservices.azure.com/.default",
            )
            self._sync = AzureOpenAI(
                azure_ad_token_provider=tp,
                api_version=api_version,
                azure_endpoint=endpoint,
            )
            self._async = AsyncAzureOpenAI(
                azure_ad_token_provider=atp,
                api_version=api_version,
                azure_endpoint=endpoint,
            )
        else:
            key = api_key or os.environ.get("AZURE_OPENAI_API_KEY")
            if not key:
                raise ValueError("API key required when use_ad_auth=False.")
            self._sync = AzureOpenAI(api_key=key, api_version=api_version, azure_endpoint=endpoint)
            self._async = AsyncAzureOpenAI(api_key=key, api_version=api_version, azure_endpoint=endpoint)

    def _kwargs(self, texts: list[str]) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self.deployment, "input": texts, "encoding_format": "float"}
        if self._truncate_dim is not None:
            kw["dimensions"] = self._truncate_dim
        return kw

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [d.embedding for d in self._sync.embeddings.create(**self._kwargs(texts)).data]

    async def embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        resp = await self._async.embeddings.create(**self._kwargs(texts))
        return [d.embedding for d in resp.data]
```

---

## 14. Common pitfalls

| Pitfall | Fix |
| --- | --- |
| `model="text-embedding-3-small"` errors with `DeploymentNotFound` | Use the **deployment name**, not the model name. |
| 401 on first call from VM | Managed identity not assigned `Cognitive Services OpenAI User` role. |
| Token expires mid-call | Use `get_bearer_token_provider`, not a raw `get_token()` call. |
| `Quota exceeded` on small batches | Per-deployment TPM is too low; raise it in portal. |
| Endpoint URL has extra path (e.g. `/openai/`) | Use the root: `https://<resource>.openai.azure.com/`. |
| Older API version doesn't support `dimensions=` | Bump `api_version` to `2024-10-21` or later. |

---

## 15. Sources

- Azure OpenAI overview — <https://learn.microsoft.com/en-us/azure/ai-services/openai/>
- Embeddings models — <https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models#embeddings-models>
- Managed Identity auth — <https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/managed-identity>
- Role-based access — <https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/role-based-access-control>
- Quotas & limits — <https://learn.microsoft.com/en-us/azure/ai-services/openai/quotas-limits>
- Batch model deploys — <https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-batch-model-openai-embeddings>
- Pricing — <https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/>
- `openai` Python SDK — <https://github.com/openai/openai-python>
- `azure-identity` — <https://github.com/Azure/azure-sdk-for-python/tree/main/sdk/identity/azure-identity>

---

**Next**: `05-sentence-transformers.md` for the local / no-API option, or
jump to `08-embedder-interface-design.md` for the unified ABC.
