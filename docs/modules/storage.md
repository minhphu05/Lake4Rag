# Storage module

Lake4Rag's storage layer is responsible for **persisting** Bronze / Silver / Gold tables and exposing the **Change Data Feed** the Syncer needs to drive sinks.

The default (and only first-party) implementation is `DeltaLakeStorage`, backed by [`delta-rs`](https://github.com/delta-io/delta-rs).

## `DeltaLakeStorage`

```python
from lake4rag.storage import DeltaLakeStorage

storage = DeltaLakeStorage(
    base_uri="abfss://rag-lake@account.dfs.core.windows.net/",
    storage_options={
        "azure_tenant_id":     "...",
        "azure_client_id":     "...",
        "azure_client_secret": "...",
    },
    enable_cdf=True,    # default; required for Sink CDF replay
)
```

| Parameter | Default | Notes |
|---|---|---|
| `base_uri` | (required) | Local (`file:///`) or cloud (`s3://`, `abfss://`, `gs://`). |
| `storage_options` | `None` | Forwarded verbatim to `delta-rs`. |
| `enable_cdf` | `True` | Enables Delta Change Data Feed on new tables. |

## What ends up on disk

```
<base_uri>/
├── bronze/
│   ├── _delta_log/        ← transaction log (state lives here)
│   └── *.parquet
├── silver/
│   ├── _delta_log/
│   └── *.parquet
├── gold/
│   ├── _delta_log/
│   └── *.parquet
└── _checkpoints/
    └── sink_<name>.json   ← per-sink watermark
```

You can `aws s3 ls` / `az storage blob list` your bucket and see exactly what Lake4Rag wrote. No hidden registry.

## API

```python
from lake4rag.storage import StorageLayer

storage.exists(StorageLayer.GOLD)               # bool
storage.read(StorageLayer.GOLD)                 # -> Polars DataFrame
storage.append(StorageLayer.BRONZE, df)         # -> new version int
storage.merge(StorageLayer.SILVER, df, key="chunk_id")
storage.delete(StorageLayer.SILVER, predicate="doc_id = 'xyz'")
storage.current_version(StorageLayer.GOLD)      # -> int (-1 if absent)

events = storage.iter_changes(
    StorageLayer.GOLD,
    starting_version=last_synced_version,
    key="chunk_id",
)
# -> list[ChangeEvent(op="insert"|"update"|"delete", chunk_id, row, version)]

storage.vacuum(StorageLayer.GOLD, retention_hours=168)
storage.optimize(StorageLayer.GOLD)
```

## Time-travel

Once you have a Delta table on disk, you can read it as of any past version with the `deltalake` library directly:

```python
from deltalake import DeltaTable

dt = DeltaTable("s3://bucket/lake/gold")
old = dt.to_pyarrow_table(load_options={"version": 7})
yday = dt.to_pyarrow_table(load_options={"timestamp": "2026-05-14T00:00:00Z"})
```

This is gold (pun intended) for audits, regression tests, and "which version of the policy did we use?" investigations.

## Maintenance

For long-running production tables, schedule periodic maintenance:

```python
storage.optimize(StorageLayer.GOLD)                          # compact small files
storage.vacuum(StorageLayer.GOLD, retention_hours=24 * 14)   # remove old files
```

`optimize()` compacts small Parquet files into bigger ones (so reads are faster). `vacuum()` deletes data files that are no longer referenced by *any* live version newer than the retention horizon. Be conservative with retention -- once vacuumed, time-travel beyond that point is gone.

## Other backends

The `BaseStorage` ABC is small enough that an Iceberg-backed implementation is feasible (and on the roadmap). If you need it sooner, contributions are welcome -- see [`CONTRIBUTING.md`](https://github.com/lake4rag/lake4rag/blob/main/CONTRIBUTING.md).
