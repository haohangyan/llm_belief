"""Locations of the external INDRA data files."""

from pathlib import Path


SCRATCH_DATA_DIRECTORY = Path("/scratch/h.yan/data/llm_belief_data")
DATA_DIRECTORY = (
    SCRATCH_DATA_DIRECTORY
    if SCRATCH_DATA_DIRECTORY.exists()
    else Path.home() / ".data" / "llm_belief_data"
)

CURATIONS_PATH = DATA_DIRECTORY / "indra_assembly_curations.json"
CORPUS_JSON_PATH = DATA_DIRECTORY / "indra_benchmark_corpus.json.gz"
CORPUS_PICKLE_PATH = DATA_DIRECTORY / "indra_benchmark_corpus.pkl"
SCRATCH_PROCESSED_STATEMENTS_PATH = Path(
    "/scratch/h.yan/data/processed_statements.tsv.gz"
)
PROCESSED_STATEMENTS_PATH = (
    SCRATCH_PROCESSED_STATEMENTS_PATH
    if SCRATCH_PROCESSED_STATEMENTS_PATH.exists()
    else Path.home()
    / ".data"
    / "readonly_pipeline"
    / "processed_statements.tsv.gz"
)
INDRA_DB_LITE_PATH = DATA_DIRECTORY / "indra_lite.db"
ABSTRACT_CACHE_PATH = DATA_DIRECTORY / "abstract_cache.db"
UNIPROT_CACHE_PATH = DATA_DIRECTORY / "uniprot_cache.db"
PMCID_TO_PMID_PATH = DATA_DIRECTORY / "pmcid_to_pmid.pkl"
