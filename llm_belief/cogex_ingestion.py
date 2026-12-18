"""Build partial-ingestion files for LLM evidence verification results."""

import argparse
import csv
import gzip
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from tqdm import tqdm


EVIDENCE_TABLE = "llm_evidence_curation"
STATEMENT_TABLE = "llm_statement_correctness"
STATEMENT_PROPERTY = "llm_strength:string"
EXPECTED_STATEMENT_PROPERTY = "expected_stmt_hash:long"
EXPECTED_SOURCE_PROPERTY = "expected_source_hash:long"
HASH_MASK = (1 << 64) - 1
PYSTOW_HOME = Path(os.environ.get("PYSTOW_HOME", Path.home() / ".data"))
DEFAULT_EVIDENCE_NODES = (
    PYSTOW_HOME
    / "indra"
    / "cogex"
    / "indra_db_evidence"
    / "nodes_Evidence.tsv.gz"
)
DEFAULT_STATEMENT_EDGES = (
    PYSTOW_HOME / "indra" / "cogex" / "database" / "edges.tsv.gz"
)


def _require_columns(header, required, path):
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")


def _check_tables(connection, database, required_tables):
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    missing = set(required_tables) - tables
    if missing:
        raise ValueError(
            f"{database} is missing tables: {', '.join(sorted(missing))}"
        )


def evidence_key(statement_hash, source_hash):
    return (
        (int(statement_hash) & HASH_MASK) << 64
        | (int(source_hash) & HASH_MASK)
    )


def load_evidence_curations(connection):
    curations = {}
    rows = connection.execute(f"""
        SELECT statement_hash, source_hash, judgment, error_category, explanation
        FROM {EVIDENCE_TABLE}
    """)
    for statement_hash, source_hash, judgment, error_category, explanation in tqdm(
        rows, desc="Loading LLM curations", unit="row"
    ):
        if judgment == "correct":
            value = ("correct", explanation)
        elif judgment == "incorrect":
            value = (sys.intern(error_category or "incorrect"), explanation)
        else:
            value = (None, None)
        curations[evidence_key(statement_hash, source_hash)] = value
    return curations


def write_evidence_updates(connection, source, output):
    curations = load_evidence_curations(connection)
    counts = Counter()
    missing_source_hash = 0
    with gzip.open(source, "rt") as source_file, gzip.open(output, "wt") as out_file:
        reader = csv.reader(source_file, delimiter="\t")
        header = next(reader)
        _require_columns(
            header, ("id:ID", "stmt_hash:int", "evidence:string"), source
        )
        id_index = header.index("id:ID")
        statement_index = header.index("stmt_hash:int")
        evidence_index = header.index("evidence:string")
        writer = csv.writer(out_file, delimiter="\t")
        writer.writerow((
            "id:ID",
            ":LABEL",
            EXPECTED_STATEMENT_PROPERTY,
            EXPECTED_SOURCE_PROPERTY,
            "llm_verification:string",
            "llm_explanation:string",
        ))

        for row in tqdm(reader, desc="Matching Evidence nodes", unit="node"):
            evidence = json.loads(row[evidence_index])
            source_hash = evidence.get("source_hash")
            if source_hash is None:
                missing_source_hash += 1
                continue
            curation = curations.get(
                evidence_key(row[statement_index], source_hash)
            )
            if curation is None:
                counts["unmatched"] += 1
                continue
            verification, explanation = curation
            if verification is None:
                counts["uncertain"] += 1
                continue
            judgment = "correct" if verification == "correct" else "incorrect"
            counts[judgment] += 1
            writer.writerow((
                row[id_index],
                "Evidence",
                int(row[statement_index]),
                int(source_hash),
                verification,
                explanation,
            ))

    matched = counts["correct"] + counts["incorrect"]
    if not matched:
        raise RuntimeError(
            "No Evidence nodes matched the LLM database; make sure the Evidence "
            "file came from the same CoGEx build."
        )
    return counts, missing_source_hash


def write_evidence_ingestion_query(output, update_file, batch_size):
    """Write a guarded Cypher query for applying Evidence LLM properties.

    Evidence IDs are sequential build-local identifiers. The generated query
    therefore checks the statement and source hashes from the source node file
    before changing an existing Evidence node. ``MATCH`` is used deliberately:
    a mismatched update file must never create a new Evidence node.
    """
    query = f"""\
LOAD CSV WITH HEADERS
FROM 'file:///{update_file.name}' AS row
FIELDTERMINATOR '\\t'
CALL (row) {{
    MATCH (e:Evidence {{id: row['id:ID']}})
    WHERE e.stmt_hash = toInteger(row['{EXPECTED_STATEMENT_PROPERTY}'])
      AND apoc.convert.fromJsonMap(e.evidence).source_hash =
          toInteger(row['{EXPECTED_SOURCE_PROPERTY}'])
    SET e.llm_verification = row['llm_verification:string'],
        e.llm_explanation = row['llm_explanation:string']
}} IN TRANSACTIONS OF {batch_size} ROWS;
"""
    output.write_text(query)


def statement_strength(correctness_percent, total_count):
    if correctness_percent <= 33.33:
        return "weak"
    if correctness_percent > 66.66 and total_count >= 3:
        return "strong"
    return "medium"


def _write_statement_batch(connection, batch, writer, counts):
    connection.execute("DELETE FROM wanted_statement")
    connection.executemany(
        "INSERT OR IGNORE INTO wanted_statement VALUES (?)",
        ((statement_hash,) for _, statement_hash in batch),
    )
    rows = connection.execute(f"""
        SELECT wanted.statement_hash,
               correctness.correctness_percent,
               correctness.total_count
        FROM wanted_statement AS wanted
        JOIN {STATEMENT_TABLE} AS correctness
          ON correctness.statement_hash = wanted.statement_hash
    """)
    strengths = {
        statement_hash: statement_strength(correctness_percent, total_count)
        for statement_hash, correctness_percent, total_count in rows
    }
    for row, statement_hash in batch:
        strength = strengths.get(statement_hash)
        if strength is None:
            counts["unmatched"] += 1
            strength = ""
        else:
            counts["matched"] += 1
        writer.writerow((*row, strength))


def write_statement_updates(connection, source, output, batch_size):
    connection.execute("""
        CREATE TEMP TABLE wanted_statement (
            statement_hash INTEGER PRIMARY KEY
        ) WITHOUT ROWID
    """)
    counts = Counter()
    batch = []
    with gzip.open(source, "rt") as source_file, gzip.open(output, "wt") as out_file:
        reader = csv.reader(source_file, delimiter="\t")
        header = next(reader)
        _require_columns(
            header, (":START_ID", ":END_ID", ":TYPE", "stmt_hash:int"), source
        )
        if STATEMENT_PROPERTY in header:
            raise ValueError(f"{source} already contains {STATEMENT_PROPERTY}")
        statement_index = header.index("stmt_hash:int")
        writer = csv.writer(out_file, delimiter="\t")
        writer.writerow((*header, STATEMENT_PROPERTY))

        for row in tqdm(reader, desc="Matching statement edges", unit="edge"):
            batch.append((row, int(row[statement_index])))
            if len(batch) >= batch_size:
                _write_statement_batch(connection, batch, writer, counts)
                batch.clear()
        if batch:
            _write_statement_batch(connection, batch, writer, counts)

    if not counts["matched"]:
        raise RuntimeError(
            "No statement edges matched the LLM database; make sure the edge "
            "file came from the same CoGEx build."
        )
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Build CoGEx partial-ingestion files from LLM verification data."
    )
    parser.add_argument("database", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument(
        "--evidence-nodes", type=Path, default=DEFAULT_EVIDENCE_NODES
    )
    parser.add_argument(
        "--statement-edges", type=Path, default=DEFAULT_STATEMENT_EDGES
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--statements-only",
        action="store_true",
        help="Only build the complete statement edge file with the LLM property.",
    )
    mode.add_argument(
        "--evidence-only",
        action="store_true",
        help="Only build the Evidence node update file with the LLM property.",
    )
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()

    input_paths = [args.database]
    if not args.evidence_only:
        input_paths.append(args.statement_edges)
    if not args.statements_only:
        input_paths.append(args.evidence_nodes)
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    args.output_directory.mkdir(parents=True, exist_ok=True)
    statement_output = (
        args.output_directory / "edges_indra_rel_llm_verification.tsv.gz"
    )

    # The curation database is a completed, immutable pipeline input. Opening it
    # as immutable avoids SQLite lock traffic on shared HPC filesystems.
    uri = f"file:{args.database.resolve()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        required_tables = set()
        if not args.evidence_only:
            required_tables.add(STATEMENT_TABLE)
        if not args.statements_only:
            required_tables.add(EVIDENCE_TABLE)
        _check_tables(connection, args.database, required_tables)
        if not args.statements_only:
            evidence_output = (
                args.output_directory / "nodes_Evidence_llm_verification.tsv.gz"
            )
            evidence_query_output = (
                args.output_directory / "ingest_Evidence_llm_verification.cypher"
            )
            evidence_counts, missing_source_hash = write_evidence_updates(
                connection,
                args.evidence_nodes,
                evidence_output,
            )
            write_evidence_ingestion_query(
                evidence_query_output,
                evidence_output,
                args.batch_size,
            )
        if not args.evidence_only:
            statement_counts = write_statement_updates(
                connection,
                args.statement_edges,
                statement_output,
                args.batch_size,
            )

    if not args.statements_only:
        print(f"evidence_output={evidence_output}")
        print(f"evidence_ingestion_query={evidence_query_output}")
        print(
            f"evidence_correct={evidence_counts['correct']:,} "
            f"evidence_incorrect={evidence_counts['incorrect']:,} "
            f"evidence_uncertain={evidence_counts['uncertain']:,} "
            f"evidence_unmatched={evidence_counts['unmatched']:,} "
            f"evidence_missing_source_hash={missing_source_hash:,}"
        )
    if not args.evidence_only:
        print(f"statement_output={statement_output}")
        print(
            f"statement_edges_matched={statement_counts['matched']:,} "
            f"statement_edges_unmatched={statement_counts['unmatched']:,}"
        )


if __name__ == "__main__":
    main()
