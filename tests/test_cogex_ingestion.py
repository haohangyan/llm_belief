import csv
import gzip
import json
import sqlite3

from llm_belief.cogex_ingestion import (
    EVIDENCE_TABLE,
    EXPECTED_SOURCE_PROPERTY,
    EXPECTED_STATEMENT_PROPERTY,
    write_evidence_ingestion_query,
    write_evidence_updates,
)


def test_evidence_updates_keep_stable_keys(tmp_path):
    connection = sqlite3.connect(":memory:")
    connection.execute(f"""
        CREATE TABLE {EVIDENCE_TABLE} (
            statement_hash INTEGER NOT NULL,
            source_hash INTEGER NOT NULL,
            judgment TEXT NOT NULL,
            error_category TEXT,
            explanation TEXT NOT NULL,
            PRIMARY KEY (statement_hash, source_hash)
        )
    """)
    connection.execute(
        f"INSERT INTO {EVIDENCE_TABLE} VALUES (?, ?, ?, ?, ?)",
        (101, 202, "incorrect", "no_relation", "Different relation."),
    )

    source = tmp_path / "nodes_Evidence.tsv.gz"
    with gzip.open(source, "wt") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(("id:ID", ":LABEL", "evidence:string", "stmt_hash:int"))
        writer.writerow((
            "indra_evidence:7",
            "Evidence",
            json.dumps({"source_hash": 202}),
            101,
        ))

    output = tmp_path / "nodes_Evidence_llm_verification.tsv.gz"
    counts, missing_source_hash = write_evidence_updates(
        connection, source, output
    )

    with gzip.open(output, "rt") as file:
        rows = list(csv.reader(file, delimiter="\t"))
    assert rows == [
        [
            "id:ID",
            ":LABEL",
            EXPECTED_STATEMENT_PROPERTY,
            EXPECTED_SOURCE_PROPERTY,
            "llm_verification:string",
            "llm_explanation:string",
        ],
        [
            "indra_evidence:7",
            "Evidence",
            "101",
            "202",
            "no_relation",
            "Different relation.",
        ],
    ]
    assert counts == {"incorrect": 1}
    assert missing_source_hash == 0


def test_evidence_ingestion_query_is_guarded(tmp_path):
    update_file = tmp_path / "nodes_Evidence_llm_verification.tsv.gz"
    query_file = tmp_path / "ingest_Evidence_llm_verification.cypher"

    write_evidence_ingestion_query(query_file, update_file, 123)
    query = query_file.read_text()

    assert "MATCH (e:Evidence {id: row['id:ID']})" in query
    assert "MERGE" not in query
    assert EXPECTED_STATEMENT_PROPERTY in query
    assert EXPECTED_SOURCE_PROPERTY in query
    assert "apoc.convert.fromJsonMap(e.evidence).source_hash" in query
    assert "IN TRANSACTIONS OF 123 ROWS" in query
