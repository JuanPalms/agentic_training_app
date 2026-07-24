# data/training_science

Knowledge base input for R2's evidence-backed programming (rep ranges, rest,
weekly split). Drop **trusted, up-to-date, text-selectable PDFs** here
(reviews, meta-analyses, position stands — no OCR support; scanned/image-only
PDFs are skipped with a warning).

## Citations (important)

Each generated evidence card's citation comes from the ingested document's
metadata, never from an LLM's memory. To guarantee an exact citation, add a
**sidecar** next to each PDF named `<paper>.pdf.meta.yaml`:

```yaml
# schoenfeld_2017_volume.pdf.meta.yaml
titulo: "Dose-response relationship between weekly resistance training volume and increases in muscle mass"
autores: "Schoenfeld BJ, Ogborn D, Krieger JW"
anio: 2017
fuente: "Journal of Sports Sciences"
doi: "10.1080/02640414.2016.1210197"
```

If a sidecar is absent, the pipeline extracts the citation best-effort from the
PDF's first page and flags it `citation_verified: false` for you to review.

## Two-step flow

```bash
# 1. Ingest the PDFs into the Pinecone `training-science` namespace:
uv run python -m agentic_training_app.ingestion.ingest_training_science

# 2. Generate candidate evidence cards mined from that corpus:
uv run python -m agentic_training_app.ai.evidence_builder
#    -> writes config/evidencia_entrenamiento.candidato.yaml
```

Then review the candidate file (especially any `citation_verified: false`
cards) and promote it to `config/evidencia_entrenamiento.yaml`, which R2 reads.

Both scripts handle an empty/missing directory or un-ingested corpus gracefully
(log a message, exit 0) — they are never run from the FastAPI request path.
