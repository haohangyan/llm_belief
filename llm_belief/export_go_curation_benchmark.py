"""Export human-curated gene/family-GO evidence as a benchmark."""

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from llm_belief.data import iter_tsv_statements
from llm_belief.export_chemical_curation_benchmark import (
    _get_gold,
    _load_curations,
)
from llm_belief.filter_statement_hashes import statement_has_gene_go
from llm_belief.locations import CURATIONS_PATH, PROCESSED_STATEMENTS_PATH


def export_benchmark(
    curations_path,
    processed_statements,
    statement_hashes,
    output,
    refresh=False,
):
    """Write curated evidence for statements containing gene/family and GO."""
    with Path(statement_hashes).open("rb") as file:
        wanted = {int(value) for value in pickle.load(file)}

    curations = _load_curations(curations_path, refresh)
    matched_curations = [
        curation
        for curation in curations
        if curation.get("pa_hash") is not None
        and int(curation["pa_hash"]) in wanted
    ]
    gold, statement_level, conflicts = _get_gold(matched_curations)

    targets_by_statement = defaultdict(set)
    for statement_hash, source_hash in gold:
        targets_by_statement[statement_hash].add(source_hash)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    found = set()
    rows_written = 0
    without_text = 0
    with output.open("w", encoding="utf-8") as file:
        statements = tqdm(
            iter_tsv_statements(processed_statements, set(targets_by_statement)),
            desc="Matching curated gene-GO evidence",
            unit="stmt",
            unit_scale=True,
        )
        for statement_hash, statement in statements:
            source_hashes = targets_by_statement.get(statement_hash)
            if not source_hashes or not statement_has_gene_go(statement):
                continue

            for evidence in statement.evidence:
                source_hash = evidence.get_source_hash()
                pair = (statement_hash, source_hash)
                if source_hash not in source_hashes or pair in found:
                    continue
                found.add(pair)
                if not evidence.text:
                    without_text += 1
                    continue

                statement_json = statement.to_json()
                statement_json["evidence"] = [evidence.to_json()]
                row = {
                    "statement_hash": statement_hash,
                    "source_hash": source_hash,
                    "statement": str(statement),
                    "statement_json": statement_json,
                    "evidence_text": evidence.text,
                    "source_api": evidence.source_api,
                    "pmid": evidence.pmid or evidence.text_refs.get("PMID"),
                    "label": gold[pair]["label"],
                    "gold_tags": gold[pair]["tags"],
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_written += 1

            if len(found) == len(gold):
                break

    print(f"curations={len(curations):,}")
    print(f"gene_go_statement_hashes={len(wanted):,}")
    print(f"matching_curation_rows={len(matched_curations):,}")
    print(f"evidence_pairs={len(gold):,}")
    print(f"statement_level_skipped={statement_level:,}")
    print(f"conflicting_pairs_skipped={conflicts:,}")
    print(f"corpus_pairs_missing={len(gold) - len(found):,}")
    print(f"evidence_without_text={without_text:,}")
    print(f"gene_go_benchmark={rows_written:,}")
    print(f"output={output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curations", type=Path, default=CURATIONS_PATH)
    parser.add_argument(
        "--processed-statements",
        type=Path,
        default=PROCESSED_STATEMENTS_PATH,
    )
    parser.add_argument("--statement-hashes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--refresh-curations",
        action="store_true",
        help="Download all curations with indra_db_rest.get_curations().",
    )
    args = parser.parse_args()
    export_benchmark(
        args.curations,
        args.processed_statements,
        args.statement_hashes,
        args.output,
        args.refresh_curations,
    )


if __name__ == "__main__":
    main()
