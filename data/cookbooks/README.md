# data/cookbooks

Drop 1-3 text-selectable PDF cookbooks here (no OCR support - scanned/image-only
PDFs will be skipped with a warning, per SPEC.md R5's explicit out-of-scope note).

After adding/changing PDFs, run the ingestion pipeline manually:

    uv run python -m agentic_training_app.ingestion.ingest_cookbooks

This directory is intentionally empty in version control until real cookbook
PDFs are sourced - the ingestion pipeline handles an empty/missing directory
gracefully (logs a message, exits 0) rather than crashing.
