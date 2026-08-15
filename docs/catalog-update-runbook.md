# Offline catalog update

`catalog-update` is the maintenance path for adding a digital-product table to
the local SQLite catalog. It does not retrain either model and does not modify
the web frontend.

## Input contract

- The data file is UTF-8 CSV or a single-sheet XLSX.
- Its header must exactly match the ordered `columns` in the JSON manifest.
- Every column type is explicitly `TEXT`, `INTEGER`, or `REAL`.
- Empty cells become SQL `NULL`; invalid numeric values stop the update.
- Table aliases route product words such as `手机` to the imported table.
- Field aliases link customer wording such as `芯片` to a real column.
- Component columns enable catalog-backed canonical matching such as a short
  processor name matching its unique full stored value.
- Semantic columns enable compound membership matching for values such as
  `摄影/游戏`.

Start from [catalog-smartphone.example.json](../configs/catalog-smartphone.example.json).
Do not declare joins unless they are implemented and reviewed in code; this
command intentionally imports one independent table at a time.

## Validate without changing live data

```bash
python -m nl2sql.cli catalog-update \
  --input-path /mnt/workspace/smartphone.csv \
  --config-path configs/catalog-smartphone.example.json \
  --artifacts-dir artifacts \
  --dry-run
```

The report is written to `artifacts/metrics/catalog-update-latest.json`. A dry
run does not change the database, catalog, or backup directory.

## Commit an update

Stop the Web Agent before the file replacement, then run:

```bash
python -m nl2sql.cli catalog-update \
  --input-path /mnt/workspace/smartphone.csv \
  --config-path configs/catalog-smartphone.example.json \
  --artifacts-dir artifacts
```

An existing table is protected by default. Replace it only when intended:

```bash
python -m nl2sql.cli catalog-update \
  --input-path /mnt/workspace/smartphone.csv \
  --config-path configs/catalog-smartphone.example.json \
  --artifacts-dir artifacts \
  --replace
```

Each committed update backs up `competition.sqlite3` and
`schema_catalog.json` under `artifacts/data/backups/catalog-update-<timestamp>`.
That directory also contains the canonical JSON update report. A short-lived
transaction marker lets the next CLI or Web Agent startup recover the previous
pair if the process stops between the two atomic file replacements.
The legacy database filename is retained for runtime compatibility and stores
the local product catalog.

## Reload

Restart only the Web Agent after a committed update. The Qwen2.5 SQL model and
optional Qwen3.5 answer renderer do not need to restart. The Web Agent loads
the database, schema catalog, aliases, and value index at process startup.

The Web Agent does not use the legacy `semantic-plan` strategy. If an offline
workflow still uses that strategy, the update report marks its semantic catalog
as stale and that workflow must run `build-semantic-catalog` again before use.
