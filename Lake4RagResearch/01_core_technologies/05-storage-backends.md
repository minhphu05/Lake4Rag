# Storage Backends — Where Lake4Rag Puts the Lake

> **Lake4Rag's storage substrate.** Lake4Rag inherits its multi-cloud
> portability from the Rust `object_store` crate that `delta-rs` uses
> internally. The same Python code — `df.write_delta(uri, storage_options=...)`
> — works against AWS S3, Azure Data Lake Gen2, Google Cloud Storage, MinIO,
> or a local filesystem. This file documents every backend, every auth mode,
> and every performance/cost knob.

## 1. The Big Picture

Delta-rs sits on top of [`object_store`](https://docs.rs/object_store/) — a
Rust crate that abstracts cloud blob storage. The same crate powers Polars'
`scan_parquet`, DataFusion, Arrow Flight, and many other tools. The
abstraction means Lake4Rag does not implement any cloud SDK code itself; it
just passes URIs and storage options through to `delta-rs`, which passes
them to `object_store`.

### 1.1 Backend matrix

| Backend                     | URI scheme          | Lake4Rag uses for       |
|-----------------------------|---------------------|--------------------------|
| Local filesystem            | `file://` or path   | Dev, CI, tests           |
| AWS S3                      | `s3://`, `s3a://`   | AWS-hosted production    |
| MinIO / R2 / Wasabi (S3-API)| `s3://` + endpoint  | On-prem / cheap egress   |
| Azure Data Lake Gen2        | `abfss://`, `abfs://` | Azure-hosted production |
| Azure Blob (flat namespace) | `az://`             | Legacy Azure containers  |
| Google Cloud Storage        | `gs://`             | GCP-hosted production    |
| HTTP / Unity Catalog        | `https://...`       | Managed catalogs         |
| HuggingFace                 | `hf://`             | Read-only ingest         |

### 1.2 `object_store` version (May 2026)

| Crate          | Latest  | Notes                                  |
|----------------|---------|----------------------------------------|
| `object_store` | 0.13.2  | Used by `delta-rs` 1.5; conditional PUT for S3-compatible |

## 2. Local Filesystem

The simplest backend. No credentials, just paths.

### 2.1 URIs

```python
"file:///c:/projects/03_Export/Lake4RagResearch/bronze/raw_docs"      # explicit
"/var/lake4rag/bronze/raw_docs"                                        # implicit POSIX
"./bronze/raw_docs"                                                    # relative
r"C:\lake4rag\bronze\raw_docs"                                         # Windows (works on Win)
```

### 2.2 Usage

```python
import polars as pl

df = pl.DataFrame({"x": [1, 2, 3]})
df.write_delta("./bronze/raw_docs", mode="append")

back = pl.read_delta("./bronze/raw_docs")
```

### 2.3 When to use

- Unit tests.
- CI runs (use a `tmp_path` fixture).
- Local development before pushing to cloud.
- Small single-machine deployments (with a network filesystem mounted, e.g.
  NFS or SMB).

### 2.4 Concurrency caveat

Local filesystems use `rename()` for the atomic commit. On most POSIX
filesystems this is atomic across the same mount; on NFS v3 it's *probably*
atomic; on SMB it depends on the server. For production-grade concurrency,
move to a real object store.

## 3. Amazon S3

The reference cloud backend. Used at scale by countless Delta tables.

### 3.1 URIs

```
s3://lake4rag-prod/silver/chunks
s3a://lake4rag-prod/silver/chunks                # Hadoop alias (also works)
```

### 3.2 Authentication options

| Method                       | `storage_options` keys                                |
|------------------------------|-------------------------------------------------------|
| Static access keys           | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`          |
| Temporary STS credentials    | + `AWS_SESSION_TOKEN`                                 |
| EC2 instance profile (IMDS)  | none (auto-discovered)                                |
| ECS task role                | `aws_container_credentials_relative_uri`              |
| IRSA (EKS pod identity)      | `aws_web_identity_token_file`, `aws_role_arn`         |
| Profile from `~/.aws/credentials` | `profile=...` (delta-rs 1.5+)                    |

> Important: `delta-rs` does **not** use `boto3` and therefore does **not**
> auto-pick up `~/.aws/credentials`. If you rely on that file in dev, either
> set `AWS_PROFILE` + `profile` storage option, or export the keys as env
> vars before running your pipeline.

### 3.3 Locking: DynamoDB vs ETag

Plain S3 does not natively support `PUT-If-None-Match` for arbitrary objects
in all regions, so safe concurrent Delta writes require an external lock.

**Option A — DynamoDB (classic, fully supported):**

```bash
aws dynamodb create-table \
  --table-name delta_log \
  --attribute-definitions AttributeName=tablePath,AttributeType=S AttributeName=fileName,AttributeType=S \
  --key-schema AttributeName=tablePath,KeyType=HASH AttributeName=fileName,KeyType=RANGE \
  --provisioned-throughput ReadCapacityUnits=5,WriteCapacityUnits=5
```

```python
storage_options = {
    "AWS_REGION": "us-west-2",
    "AWS_ACCESS_KEY_ID": "...",
    "AWS_SECRET_ACCESS_KEY": "...",
    "AWS_S3_LOCKING_PROVIDER": "dynamodb",
    "DELTA_DYNAMO_TABLE_NAME": "delta_log",
}
df.write_delta("s3://lake4rag-prod/silver/chunks", storage_options=storage_options)
```

**Option B — Conditional PUT (S3 native, late 2024+):**

S3 now supports `If-None-Match: *` for object PUTs. `delta-rs` 1.0+ uses
this when you set:

```python
storage_options = {
    "AWS_REGION": "us-west-2",
    "AWS_ACCESS_KEY_ID": "...",
    "AWS_SECRET_ACCESS_KEY": "...",
    "aws_conditional_put": "etag",
}
```

Strongly preferred for new deployments — no DynamoDB cost, no extra moving
part.

**Option C — Single-writer (no lock):**

If you can guarantee only one writer (e.g., a Kubernetes singleton
deployment), set:

```python
storage_options = {"AWS_S3_ALLOW_UNSAFE_RENAME": "true"}
```

Lake4Rag CI uses Option B for new deployments and Option A for existing
DynamoDB-backed tables.

### 3.4 Required IAM permissions

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"],
      "Resource": [
        "arn:aws:s3:::lake4rag-prod",
        "arn:aws:s3:::lake4rag-prod/*"
      ]
    }
  ]
}
```

Add DynamoDB permissions only if using Option A:

```json
{
  "Effect": "Allow",
  "Action": ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem", "dynamodb:Query"],
  "Resource": "arn:aws:dynamodb:us-west-2:123456789012:table/delta_log"
}
```

### 3.5 Full configuration key reference

| Key                              | Env var                              | What it does                                |
|----------------------------------|--------------------------------------|----------------------------------------------|
| `access_key_id`                  | `AWS_ACCESS_KEY_ID`                  | Access key                                   |
| `secret_access_key`              | `AWS_SECRET_ACCESS_KEY`              | Secret key                                   |
| `region`                         | `AWS_REGION` / `AWS_DEFAULT_REGION`  | Bucket region                                |
| `endpoint`                       | `AWS_ENDPOINT_URL`                   | Custom endpoint (MinIO, R2, LocalStack)      |
| `token`                          | `AWS_SESSION_TOKEN`                  | STS session token                            |
| `virtual_hosted_style_request`   | `AWS_VIRTUAL_HOSTED_STYLE_REQUEST`   | `true` = virtual host, `false` = path style |
| `aws_unsigned_payload`           | —                                    | Skip payload signing                         |
| `aws_checksum_algorithm`         | —                                    | `sha256`, `crc32c`, etc.                     |
| `aws_copy_if_not_exists`         | —                                    | How to do copy-if-absent                     |
| `aws_conditional_put`            | —                                    | `etag` for conditional PUT support           |
| `aws_skip_signature`             | —                                    | `true` for anonymous reads                   |
| `aws_s3_express`                 | —                                    | S3 Express One Zone support                  |
| `aws_request_payer`              | —                                    | Requester-pays buckets                       |
| `aws_web_identity_token_file`    | `AWS_WEB_IDENTITY_TOKEN_FILE`        | OIDC token file (IRSA)                       |
| `aws_role_arn`                   | `AWS_ROLE_ARN`                       | IAM role to assume                           |
| `aws_role_session_name`          | `AWS_ROLE_SESSION_NAME`              | Session name                                 |
| `AWS_S3_LOCKING_PROVIDER`        | same                                 | `dynamodb`                                   |
| `DELTA_DYNAMO_TABLE_NAME`        | same                                 | Lock table name                              |
| `AWS_S3_ALLOW_UNSAFE_RENAME`     | same                                 | Disable locking                              |
| `allow_http`                     | —                                    | `true` for HTTP endpoints (MinIO)            |

## 4. MinIO / R2 / Wasabi (S3-Compatible)

S3-compatible stores all use the AWS keys, plus an `endpoint` override.

### 4.1 MinIO (on-prem, self-hosted)

`docker-compose.yml`:

```yaml
services:
  minio:
    image: quay.io/minio/minio:latest
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: minioadmin
    ports:
      - "9000:9000"
      - "9001:9001"
    volumes:
      - minio-data:/data
volumes:
  minio-data:
```

Python:

```python
storage_options = {
    "AWS_ACCESS_KEY_ID": "minioadmin",
    "AWS_SECRET_ACCESS_KEY": "minioadmin",
    "AWS_ENDPOINT_URL": "http://localhost:9000",
    "AWS_REGION": "us-east-1",         # any value; MinIO ignores
    "allow_http": "true",               # HTTP (not HTTPS) endpoint
    "aws_conditional_put": "etag",      # safe concurrent writes
}

df.write_delta("s3://lake4rag-dev/silver/chunks", storage_options=storage_options)
```

Pre-create the bucket with `mc mb local/lake4rag-dev` or via the MinIO console.

### 4.2 Cloudflare R2

```python
storage_options = {
    "AWS_ACCESS_KEY_ID": "<R2 access key>",
    "AWS_SECRET_ACCESS_KEY": "<R2 secret>",
    "AWS_ENDPOINT_URL": "https://<account-id>.r2.cloudflarestorage.com",
    "AWS_REGION": "auto",
    "aws_conditional_put": "etag",
}
df.write_delta("s3://lake4rag-r2/silver/chunks", storage_options=storage_options)
```

R2's free egress makes it attractive for serving Gold embeddings to many
read clients.

### 4.3 HTTPS with self-signed certs

```python
storage_options["allow_invalid_certificates"] = "true"   # dev/test only!
```

## 5. Azure Data Lake Storage Gen2 (ADLS)

The preferred Azure backend. Hierarchical namespace + native conditional PUT.

### 5.1 URIs

```
abfss://<container>@<account>.dfs.core.windows.net/silver/chunks   # preferred (TLS, full)
abfs://<container>@<account>.dfs.core.windows.net/silver/chunks    # also valid, prefer abfss
az://<container>/silver/chunks                                     # short form
```

> Use `abfss://` for production. The `s` in `abfss` means TLS.

### 5.2 Authentication options

| Method                     | `storage_options` keys                                |
|----------------------------|--------------------------------------------------------|
| Account key                | `account_name`, `access_key`                          |
| Service Principal (client + secret) | `client_id`, `client_secret`, `tenant_id`     |
| SAS token                  | `sas_key`                                              |
| Bearer token (existing AAD token) | `bearer_token`                                 |
| Azure CLI (dev)            | `tenant_id`, `azure_use_azure_cli=true`               |
| Managed Identity (System / User) | `msi_endpoint`, `object_id` / `msi_resource_id` |
| Workload Identity (AKS, federated) | `federated_token_file`, `tenant_id`, `client_id` |
| Microsoft Fabric notebook  | `use_fabric_endpoint=true`, `bearer_token=...`         |
| Azurite emulator (dev)     | `use_emulator=true`                                    |

### 5.3 Example: Account key

```python
storage_options = {
    "account_name": "myacct",
    "access_key": "<storage account key>",
}
df.write_delta(
    "abfss://lake4rag@myacct.dfs.core.windows.net/silver/chunks",
    storage_options=storage_options,
)
```

### 5.4 Example: Service principal

```python
storage_options = {
    "azure_storage_account_name": "myacct",
    "azure_client_id": "00000000-0000-0000-0000-000000000000",
    "azure_client_secret": os.environ["AZURE_CLIENT_SECRET"],
    "azure_tenant_id": "11111111-1111-1111-1111-111111111111",
}
df.write_delta(
    "abfss://lake4rag@myacct.dfs.core.windows.net/silver/chunks",
    storage_options=storage_options,
)
```

### 5.5 Example: Azure CLI (developer machine)

```bash
az login
az account set --subscription <sub-id>
```

```python
storage_options = {
    "azure_tenant_id": "<tenant-id>",
    "azure_use_azure_cli": "true",
}
df.write_delta(
    "abfss://lake4rag@myacct.dfs.core.windows.net/silver/chunks",
    storage_options=storage_options,
)
```

### 5.6 Example: Workload Identity in AKS (production preferred)

```python
storage_options = {
    "azure_storage_account_name": "myacct",
    "azure_tenant_id": "<tenant>",
    "azure_client_id": "<workload-identity-client-id>",
    "azure_federated_token_file": "/var/run/secrets/azure/tokens/azure-identity-token",
}
df.write_delta(
    "abfss://lake4rag@myacct.dfs.core.windows.net/silver/chunks",
    storage_options=storage_options,
)
```

### 5.7 Example: Microsoft Fabric notebook

```python
import notebookutils

storage_options = {
    "bearer_token": notebookutils.credentials.getToken("storage"),
    "use_fabric_endpoint": "true",
}
df.write_delta(
    "abfss://<workspace>@onelake.dfs.fabric.microsoft.com/<lakehouse>.Lakehouse/Tables/chunks",
    storage_options=storage_options,
)
```

### 5.8 Full configuration key reference (ADLS)

| Key                  | Env var                            | What it does                          |
|----------------------|------------------------------------|----------------------------------------|
| `account_name`       | `AZURE_STORAGE_ACCOUNT_NAME`       | Storage account                        |
| `access_key`         | `AZURE_STORAGE_ACCOUNT_KEY`        | Account key                            |
| `client_id`          | `AZURE_STORAGE_CLIENT_ID`          | SP client ID                           |
| `client_secret`      | `AZURE_STORAGE_CLIENT_SECRET`      | SP client secret                       |
| `tenant_id`          | `AZURE_STORAGE_TENANT_ID`          | AAD tenant                             |
| `sas_key`            | `AZURE_STORAGE_SAS_KEY`            | SAS token (percent-encoded)            |
| `bearer_token`       | `AZURE_STORAGE_TOKEN`              | Bearer token                           |
| `use_emulator`       | `AZURE_STORAGE_USE_EMULATOR`       | Azurite emulator                       |
| `endpoint`           | `AZURE_STORAGE_ENDPOINT`           | Custom endpoint URL                    |
| `use_azure_cli`      | `AZURE_STORAGE_USE_AZURE_CLI`      | Use `az login` credentials             |
| `federated_token_file` | `AZURE_FEDERATED_TOKEN_FILE`     | Workload identity token file           |
| `msi_endpoint`       | `IDENTITY_ENDPOINT`                | MSI endpoint                           |
| `object_id`          | `AZURE_STORAGE_OBJECT_ID`          | MSI object ID                          |
| `msi_resource_id`    | `AZURE_STORAGE_MSI_RESOURCE_ID`    | MSI resource ID                        |
| `use_fabric_endpoint`| `AZURE_STORAGE_USE_FABRIC_ENDPOINT`| Microsoft Fabric (OneLake)             |
| `disable_tagging`    | `AZURE_STORAGE_DISABLE_TAGGING`    | Disable blob tagging                   |

### 5.9 Why ADLS Gen2 is great for Lake4Rag

- **Hierarchical namespace.** `DELETE` and `RENAME` on a directory are O(1)
  operations, not O(N-objects). This makes `vacuum` and partition deletes
  dramatically faster than flat S3.
- **Conditional PUT native.** No DynamoDB-equivalent needed.
- **Workload Identity.** Production AKS pods get tokens automatically.
- **Cheap intra-region traffic** for Foundry / OpenAI integrations.

## 6. Google Cloud Storage (GCS)

### 6.1 URIs

```
gs://lake4rag-prod/silver/chunks
```

### 6.2 Authentication options

| Method                              | `storage_options` keys                       |
|-------------------------------------|----------------------------------------------|
| Service account JSON file path      | `service_account` / `google_service_account` |
| Service account JSON string         | `service_account_key` / `google_service_account_key` |
| Application Default Credentials (ADC) | nothing — `gcloud auth application-default login` or GCE metadata |

### 6.3 Example: service account JSON file

```python
storage_options = {
    "service_account": "/secrets/gcs-sa.json",
}
df.write_delta("gs://lake4rag-prod/silver/chunks", storage_options=storage_options)
```

### 6.4 Example: service account JSON string (Kubernetes secret)

```python
import os
storage_options = {
    "google_service_account_key": os.environ["GCS_SA_KEY_JSON"],
}
df.write_delta("gs://lake4rag-prod/silver/chunks", storage_options=storage_options)
```

### 6.5 Example: ADC on GCE / GKE

```python
df.write_delta("gs://lake4rag-prod/silver/chunks")    # no storage_options needed
```

### 6.6 Required IAM permissions

The service account or principal needs:

- `storage.objects.create`
- `storage.objects.delete`   (for overwrite/vacuum)
- `storage.objects.get`
- `storage.objects.list`

Grant via the `roles/storage.objectAdmin` role on the bucket.

### 6.7 GCS Locking

GCS supports `If-Generation-Match: 0` (analogous to `If-None-Match: *`)
natively, so safe concurrent writes work out of the box on `delta-rs` 0.29+.

## 7. Unity Catalog / HTTPS REST

`delta-rs` 0.25+ supports reading Unity Catalog managed Delta tables via
HTTPS endpoints. Used in Databricks-integrated deployments.

```python
storage_options = {
    "databricks_workspace": "https://<workspace>.databricks.com",
    "databricks_token": "<PAT>",
}
df = pl.read_delta(
    "https://<workspace>.databricks.com/api/2.0/unity-catalog/tables/main.lake4rag.chunks",
    storage_options=storage_options,
)
```

Lake4Rag treats Unity Catalog as an *optional* discovery layer — pipelines
still read/write Delta directly to the underlying ADLS/S3 path.

## 8. HuggingFace (read-only)

For ingesting public corpora directly from HuggingFace datasets.

```python
df = pl.read_parquet(
    "hf://datasets/wikitext/wikitext-103-v1/train-00000-of-00001.parquet",
    storage_options={"hf_token": "<optional for private datasets>"},
)
```

Not used for Delta writes; only as a Bronze ingestion source.

## 9. The `object_store` Rust Crate

Everything above is a thin wrapper over the Rust `object_store` crate. Its
config-key enums are the source of truth:

- AWS: https://docs.rs/object_store/latest/object_store/aws/enum.AmazonS3ConfigKey.html
- Azure: https://docs.rs/object_store/latest/object_store/azure/enum.AzureConfigKey.html
- GCP: https://docs.rs/object_store/latest/object_store/gcp/enum.GoogleConfigKey.html

Storage options accept these keys in **lower_snake_case** *or* their
`UPPER_SNAKE_CASE` env var equivalents. Both work; pick a style and be
consistent in your Lake4Rag config.

### 9.1 HTTP client knobs (cross-backend)

Useful when running behind a corporate proxy or in a slow network:

| Key                          | Effect                                        |
|------------------------------|------------------------------------------------|
| `timeout`                    | Request timeout (e.g. `60s`)                  |
| `connect_timeout`            | Connection establishment timeout              |
| `pool_idle_timeout`          | Idle connection cleanup                       |
| `pool_max_idle_per_host`     | Max idle connections                          |
| `http2_keep_alive_interval`  | HTTP/2 keepalive                              |
| `user_agent`                 | UA string (set to `lake4rag/0.1` for logs)    |
| `proxy_url`                  | HTTP proxy URL                                |
| `proxy_ca_certificate`       | Custom CA bundle                              |
| `proxy_excludes`             | NO_PROXY-style hosts                          |
| `allow_invalid_certificates` | Skip TLS verification (dev only!)            |
| `allow_http`                 | Permit `http://` (non-TLS) endpoints          |

## 10. Performance Considerations

### 10.1 S3 throughput

- **Per-prefix limit:** S3 used to limit to 3500 writes/s per prefix; modern
  S3 auto-partitions. For Lake4Rag, a Bronze table with hot writes should
  partition by a high-entropy column (e.g. `hour(ingested_at)`) to spread
  writes across many prefixes.
- **Multipart uploads.** `delta-rs` uses multipart for files > 5 MB. The
  threshold is configurable but rarely needs touching.
- **Cross-region reads.** Always run compute in the same region as the
  bucket. Cross-region egress is 10–100× slower and 10× costlier.

### 10.2 ADLS Gen2 performance

- **Hierarchical namespace cuts directory ops** from O(N) to O(1). Vacuum
  on a partitioned table with 100 k Parquet files completes in seconds,
  not hours.
- **Throttling:** ADLS Gen2 supports up to 20 Gbps egress per account.
- **No DynamoDB tax.** Native conditional PUT means each commit is one PUT
  not three (lock + put + unlock).

### 10.3 GCS performance

- **Composite uploads** for large files; transparent.
- **Best-in-class for small-object reads** with HTTP/2 multiplexing.
- **Free intra-region egress to GCS clients in the same region.**

### 10.4 General object-store performance tips

- **Target file size.** Default ~100 MB Parquet files balance per-file
  overhead (object PUTs, log entries) with per-row-group skipping. Lake4Rag
  bumps to ~128 MB for Gold and ~64 MB for Bronze (high churn).
- **Compression.** `zstd` saves ~30 % over `snappy` for embedding columns
  but costs 2–3× more CPU on write. Lake4Rag default: `zstd` for Gold,
  `snappy` for Bronze.
- **Z-order.** After every major rebuild, `dt.optimize.z_order([key])` to
  colocate rows by the column most queried.
- **Partition column choice.** Pick a column with cardinality 10–10 000.
  Higher cardinality (`doc_id`) creates one file per value = small file
  hell. Lower cardinality (`source`) creates skew.

## 11. Cost Considerations

Approximate 2026 list prices (us-east-1 / us-east):

| Cost item                            | AWS S3                  | ADLS Gen2 Hot         | GCS Standard         |
|--------------------------------------|-------------------------|------------------------|----------------------|
| Storage / GB-month                   | $0.023                  | $0.018                | $0.020              |
| PUT (per 1 000 requests)             | $0.005                  | $0.065 (per 10 000)   | $0.005              |
| GET (per 1 000 requests)             | $0.0004                 | $0.005 (per 10 000)   | $0.0004             |
| Egress to internet (GB)              | $0.09 (after 100 GB free) | $0.087             | $0.12 / $0.085      |
| Intra-region to VPC / compute        | free                    | free                  | free                |

Notes:
- **Cloudflare R2:** $0.015/GB-month, **$0 egress**. Cheapest egress story.
- **Wasabi:** $0.0059/GB-month, free egress (with conditions). Cheap cold
  storage.
- **MinIO:** capex only (your hardware).

For a Lake4Rag deployment with 1 TB Gold (~1.5 B chunks of 1536-D float32),
storage is ~$20/month on S3 — the workload is *compute-dominated*, not
storage-dominated.

### 11.1 Storage tiers

- **S3 Intelligent-Tiering** auto-moves cold files to cheaper tiers.
  Recommend for Bronze, which is rarely re-read after Silver derivation.
- **ADLS Gen2 lifecycle policies** can move blobs to Cool / Archive after N
  days. Lake4Rag CI sets up Cool transition at 30 days for Bronze.
- **GCS Nearline / Coldline / Archive** similar pattern.

> Never tier `_delta_log/` to archive storage. Readers must reach it on
> every read. Use an exclusion rule in your lifecycle policy.

### 11.2 Egress traps to avoid

- Reading Delta from `us-east-1` while compute is in `us-west-2`: every GB
  of read is $0.02. A single full-table scan of 1 TB costs $20.
- Cross-cloud reads (S3 from Azure VM, ADLS from EC2): even worse.
- Mitigation: replicate Delta tables to the compute region with
  `dt.optimize.compact()` writing to a new path.

## 12. Lake4Rag Backend Recommendations

| Scenario                                   | Recommended backend          | Locking          |
|--------------------------------------------|------------------------------|------------------|
| Local dev / unit tests                     | Local filesystem             | Native rename    |
| Single-host on-prem prototype              | MinIO (Docker)               | `aws_conditional_put=etag` |
| AWS production                             | S3 + native conditional PUT  | `aws_conditional_put=etag` |
| AWS production (legacy)                    | S3 + DynamoDB                | `dynamodb`       |
| AWS multi-writer to non-conditional region | S3 + DynamoDB                | `dynamodb`       |
| Azure production                           | ADLS Gen2 + Workload Identity| Native           |
| Microsoft Fabric                           | OneLake (`abfss://...@onelake.dfs.fabric.microsoft.com`) | Native |
| GCP production                             | GCS + ADC                    | Native           |
| Multi-cloud / cheap egress                 | Cloudflare R2                | `aws_conditional_put=etag` |
| Cold archive                               | Wasabi or S3 IA              | n/a              |
| Databricks integration                     | ADLS Gen2 + Unity Catalog    | Native           |

## 13. Lake4Rag Position Statement

> Lake4Rag is intentionally storage-agnostic. The same pipeline code runs
> against a local folder in CI, MinIO in dev, and ADLS Gen2 (or S3 / GCS) in
> production. This portability is a direct gift from the Rust `object_store`
> crate underneath `delta-rs`. Lake4Rag exposes the connection string and
> the per-backend `storage_options` as the only user-facing surface; every
> auth mode listed in this document is supported with zero framework code
> changes. We strongly recommend conditional-PUT-based locking (S3, R2,
> MinIO 2025+) over DynamoDB for new deployments — fewer moving parts, no
> extra cost, identical safety guarantees.

## References

- delta-rs object storage docs: https://delta-io.github.io/delta-rs/integrations/object-storage/
- AWS S3 backend: https://delta-io.github.io/delta-rs/integrations/object-storage/s3/
- Azure ADLS backend: https://delta-io.github.io/delta-rs/integrations/object-storage/adls/
- GCS backend: https://delta-io.github.io/delta-rs/integrations/object-storage/gcs/
- MinIO / R2 (S3-like): https://delta-io.github.io/delta-rs/integrations/object-storage/s3-like/
- Advanced object storage config: https://delta-io.github.io/delta-rs/integrations/object-storage/special_configuration/
- `object_store` Rust crate: https://crates.io/crates/object_store
- `object_store` Rust docs: https://docs.rs/object_store/latest/object_store/
- S3 config keys: https://docs.rs/object_store/latest/object_store/aws/enum.AmazonS3ConfigKey.html
- Azure config keys: https://docs.rs/object_store/latest/object_store/azure/enum.AzureConfigKey.html
- GCP config keys: https://docs.rs/object_store/latest/object_store/gcp/enum.GoogleConfigKey.html
- S3 locking provider docs: https://delta-io.github.io/delta-rs/usage/writing/writing-to-s3-with-locking-provider/
- Microsoft Fabric + Polars (endjin, Jan 2026): https://endjin.com/blog/polars-workloads-on-microsoft-fabric
- AWS S3 pricing: https://aws.amazon.com/s3/pricing/
- Azure Storage pricing: https://azure.microsoft.com/pricing/details/storage/data-lake/
- GCS pricing: https://cloud.google.com/storage/pricing
- Cloudflare R2 pricing: https://developers.cloudflare.com/r2/pricing/
