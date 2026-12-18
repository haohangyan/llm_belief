# LLM Belief

This package uses an LLM to verify whether INDRA evidence supports its
statement. It contains tools for benchmarking the verifier, processing large
statement sets, building a SQLite database, and preparing CoGEx ingestion
files.

## Installation

Install the package from the repository root:

```bash
python -m pip install -e .
```

Every command supports `--help`:

```bash
python -m llm_belief.benchmark --help
```

Default data paths are defined in `llm_belief/locations.py`. Override the
corresponding command-line arguments when the inputs are stored elsewhere.

## 1. Run a benchmark

The benchmark compares LLM predictions with the human-curated INDRA assembly
curations. `--context full` adds UniProt, FamPlex, abstract, and MeSH context.

```bash
python -m llm_belief.benchmark \
  --provider local \
  --model openai/gpt-oss-120b \
  --context full \
  --workers 64 \
  --max-tokens 512 \
  --reasoning-effort low \
  --output outputs/gpt-oss-120b_full.jsonl
```

For only curated statements containing a FamPlex agent, add
`--famplex-only`.

The command writes:

- the prediction JSONL given by `--output`;
- `<name>_summary.json` with overall and per-category statistics;
- `<name>_categories.tsv` with the category matrix;
- `<name>_disagreements.jsonl` for manual review.

An existing output JSONL is resumed rather than restarted. Use
`--provider openai` with `OPENAI_API_KEY` to call the OpenAI API instead of an
OpenAI-compatible local server.

## 2. Process statements at scale

### Prepare shared data

Create the PMCID-to-PMID map required by the large-scale processor:

```bash
python -m llm_belief.pmcid_map --batch-size 100000
```

The abstract cache is optional but avoids repeated abstract lookups:

```bash
python -m llm_belief.abstract_cache --batch-size 1000
```

Both commands require access to the INDRA database.

### Process gene statements

Start the local vLLM servers first, then run:

```bash
python -m llm_belief.process_gene_statements \
  --workers 192 \
  --chunk-size 5000 \
  --server http://127.0.0.1:8000/v1 \
  --server http://127.0.0.1:8001/v1 \
  --server http://127.0.0.1:8002/v1
```

Results are written to a timestamped result directory as
`results_NNNN.jsonl` files. The command prints the output directory. Repeated
`--server` arguments distribute requests across the listed servers.

To process only evidence missing from an earlier run:

```bash
python -m llm_belief.process_gene_statements \
  --retry-from /path/to/previous_results \
  --workers 192 \
  --chunk-size 5000 \
  --server http://127.0.0.1:8000/v1 \
  --server http://127.0.0.1:8001/v1 \
  --server http://127.0.0.1:8002/v1
```

`--retry-from` must point to an earlier result directory containing
`results_*.jsonl`. It can be repeated when completed results are split across
multiple directories.

### Reprocess context-sensitive errors

After adding modification-site or UniProt processed-product context, rerun
only old incorrect evidence that can be affected:

```bash
python -m llm_belief.reprocess_context_updates \
  /path/to/results_directory \
  --processed-statements /path/to/processed_statements.tsv.gz \
  --workers 64 \
  --server http://127.0.0.1:8000/v1 \
  --server http://127.0.0.1:8001/v1
```

The command first scans the existing `results_*.jsonl` files and keeps only
the relevant incorrect evidence keys, then scans the processed statement dump.
It does not need the SQLite database. Add `--dry-run` to report the affected
evidence count and processed-product gene percentage without calling the model
or writing result files.

The command writes `results_zz_context_updates_*.jsonl` into the result
directory. These files sort after the original result files, so rebuilding the
SQLite database replaces the old judgments for matching evidence keys.

### Build filtered statement hash sets

Scan the processed statement dump once to build gene-only, FamPlex, and
chemical-gene hash sets:

```bash
python -m llm_belief.filter_statement_hashes
```

The files are written beside the processed statement dump. Use `--filters`
to build only selected sets, for example `--filters gene chemical-gene`.

### Export the human-curated gene-GO benchmark

Use the `gene-go` hash set to select human-curated evidence from the processed
statement dump:

```bash
python -m llm_belief.export_go_curation_benchmark \
  --curations /path/to/indra_assembly_curations.json \
  --processed-statements /path/to/processed_statements.tsv.gz \
  --statement-hashes /path/to/gene_go_stmt_hashes.pkl \
  --output benchmarks/indra_curation_gene_go_benchmark.jsonl
```

Add `--refresh-curations` in an environment with INDRA DB API credentials to
download the current curations before exporting.

### Export and run the SIGNOR chemical benchmark

Export textual SIGNOR evidence for the filtered chemical-gene statements into
a standalone benchmark file:

```bash
python -m llm_belief.export_signor_chemical_benchmark \
  --processed-statements /path/to/processed_statements.tsv.gz \
  --statement-hashes /path/to/chemical_gene_stmt_hashes.pkl \
  --output /path/to/signor_chemical_benchmark.jsonl
```

The full export can contain curated relations whose details are only available
in a referenced table or figure. Such records must be separated through manual
review before using the file as a text-entailment benchmark; the exporter does
not assign text-support labels automatically.

Run it against a local vLLM or another OpenAI-compatible endpoint:

```bash
python -m llm_belief.benchmark \
  --benchmark-file /path/to/signor_chemical_benchmark.jsonl \
  --provider local \
  --model openai/gpt-oss-120b \
  --base-url http://127.0.0.1:8001/v1 \
  --context full \
  --workers 16 \
  --max-tokens 512 \
  --reasoning-effort low \
  --output outputs/gpt-oss-120b_signor_chemical.jsonl
```

For a hosted OpenAI-compatible endpoint, set `OPENAI_API_KEY` and replace
`--base-url`. The full SIGNOR export is positive-only and measures recall. A
manually reviewed explicit silver set can include confirmed negative examples
and report accuracy, but should be documented as a separate reviewed artifact.

### Process FamPlex statements

Then pass that set to the large-scale processor:

```bash
python -m llm_belief.process_gene_statements \
  --statement-hashes /path/to/famplex_stmt_hashes.pkl \
  --famplex-context \
  --workers 192 \
  --chunk-size 5000 \
  --server http://127.0.0.1:8000/v1 \
  --server http://127.0.0.1:8001/v1
```

### Add textless database evidence

Database evidence without evidence text is treated as correct. Add it to an
existing result directory before building the SQLite database:

```bash
python -m llm_belief.add_database_evidence \
  /path/to/results_directory
```

This writes `results_database_evidence.jsonl` in that directory. Use
`--statement-hashes` when processing a set other than gene statements.

## 3. Build or update the SQLite database

Build a database from one or more result directories:

```bash
python -m llm_belief.build_curation_database \
  /path/to/results_directory_1 \
  /path/to/results_directory_2 \
  --output /path/to/curations.sqlite \
  --overwrite
```

Each positional input is a directory containing result JSONL files from
`process_gene_statements` or a retry run. One input directory is sufficient;
pass more than one to combine runs. `--output` is the SQLite file to create.

Use `--append` instead of `--overwrite` to add results to an existing
database. Appending does not recalculate statement scores, so rebuild only the
score table afterward:

```bash
python -m llm_belief.add_statement_correctness \
  /path/to/results_directory_1 \
  /path/to/results_directory_2 \
  /path/to/curations.sqlite
```

Here the result directories are the source used to recalculate the counts,
and the final positional argument is the existing SQLite database to update.

The SQLite database contains:

- `llm_evidence_curation`: one judgment per `(statement_hash, source_hash)`,
  including the explanation and error category;
- `llm_statement_correctness`: correct count, total count, and correctness
  percentage for each statement.

## 4. Build CoGEx ingestion files

The input node and edge files must come from the same CoGEx build as the
statements in the SQLite database.

Build the complete statement edge file with the LLM property:

```bash
python -m llm_belief.cogex_ingestion \
  /path/to/curations.sqlite \
  /path/to/output_directory \
  --statements-only \
  --statement-edges /path/to/cogex/edges.tsv.gz
```

Build the Evidence node update file:

```bash
python -m llm_belief.cogex_ingestion \
  /path/to/curations.sqlite \
  /path/to/output_directory \
  --evidence-only \
  --evidence-nodes /path/to/cogex/nodes_Evidence.tsv.gz
```

The first positional argument is the SQLite verification database. The second
is the directory in which the generated ingestion files will be written.
`--statement-edges` and `--evidence-nodes` are the original files produced by
the CoGEx INDRA DB processors.

Omit `--statements-only` and `--evidence-only` to create both outputs in one
run. Evidence judgments are loaded from SQLite once and matched in memory.

The outputs and added CoGEx properties are:

| Output | Property | Values |
| --- | --- | --- |
| `nodes_Evidence_llm_verification.tsv.gz` | `Evidence.llm_verification` | `correct`, or the error category for incorrect evidence |
| `nodes_Evidence_llm_verification.tsv.gz` | `Evidence.llm_explanation` | LLM explanation text |
| `edges_indra_rel_llm_verification.tsv.gz` | `indra_rel.llm_strength` | `weak`, `medium`, `strong` |

The Evidence update also keeps `expected_stmt_hash` and
`expected_source_hash` from the source node file. Evidence IDs are sequential
and are not stable across CoGEx builds, so do not apply this file with the
generic ID-only partial node importer. Use the generated
`ingest_Evidence_llm_verification.cypher` query instead. It uses `MATCH` and
checks both hashes before setting either LLM property, so a file from another
CoGEx build cannot silently attach an explanation to the wrong Evidence node.

Statement correctness levels are calculated as follows:

- `weak`: at most 33.33% of evidence is correct;
- `medium`: over 33.33% through 66.66%, or over 66.66% with fewer than
  three pieces of evidence;
- `strong`: over 66.66% with at least three pieces of evidence.

The generated files are inputs to CoGEx partial ingestion; this package does
not modify Neo4j directly.

## Script reference

| Module | Purpose |
| --- | --- |
| `benchmark` | Evaluate the verifier against curated evidence. |
| `reasoning_benchmark` | Run a grid of reasoning efforts and token limits. |
| `pmcid_map` | Export the PMCID-to-PMID lookup used by large runs. |
| `abstract_cache` | Build or update the PubMed abstract cache. |
| `filter_statement_hashes` | Create gene, FamPlex, and chemical-gene statement hash sets. |
| `process_gene_statements` | Verify every evidence item for a statement hash set. |
| `reprocess_context_updates` | Rerun errors affected by site or processed-product context. |
| `add_database_evidence` | Add textless database evidence as correct results. |
| `build_curation_database` | Build or append to the SQLite result database. |
| `add_statement_correctness` | Rebuild only the statement score table. |
| `cogex_ingestion` | Add LLM properties to CoGEx processor files. |

`context.py`, `curation.py`, `data.py`, and `llm.py` provide shared internal
logic and are not command-line entry points.
