"""Export human-curated chemical-gene evidence as a standalone benchmark."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from indra.sources import indra_db_rest
from tqdm import tqdm

from llm_belief.data import iter_tsv_statements
from llm_belief.filter_statement_hashes import statement_has_chemical_gene
from llm_belief.locations import (
    CURATIONS_PATH,
    PROCESSED_STATEMENTS_PATH,
)


def _load_curations(path, refresh):
    if refresh:
        curations = indra_db_rest.get_curations()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(curations, default=str, indent=2), encoding="utf-8"
        )
        return curations
    return json.loads(path.read_text(encoding="utf-8"))


def _get_gold(curations):
    grouped = defaultdict(list)
    statement_level = 0
    for curation in curations:
        source_hash = curation.get("source_hash")
        if source_hash is None:
            statement_level += 1
            continue
        pair = (int(curation["pa_hash"]), int(source_hash))
        grouped[pair].append(curation)

    gold = {}
    conflicts = 0
    for pair, rows in grouped.items():
        labels = {
            "correct" if row.get("tag") == "correct" else "incorrect"
            for row in rows
        }
        if len(labels) != 1:
            conflicts += 1
            continue
        gold[pair] = {
            "label": labels.pop(),
            "tags": sorted({row.get("tag") or "other" for row in rows}),
        }
    return gold, statement_level, conflicts


def export_benchmark(
    curations_path,
    processed_statements,
    output,
    refresh=False,
):
    curations = _load_curations(curations_path, refresh)
    gold, statement_level, conflicts = _get_gold(curations)
    targets_by_statement = defaultdict(set)
    for statement_hash, source_hash in gold:
        targets_by_statement[statement_hash].add(source_hash)

    output.parent.mkdir(parents=True, exist_ok=True)
    found = set()
    chemical_gene_rows = 0
    with output.open("w", encoding="utf-8") as file:
        statements = tqdm(
            iter_tsv_statements(processed_statements, set(targets_by_statement)),
            desc="Matching curated chemical-gene evidence",
            unit="stmt",
            unit_scale=bool(processed_statements),
        )
        for statement_hash, statement in statements:
            source_hashes = targets_by_statement.get(statement_hash)
            if not source_hashes:
                continue

            is_chemical_gene = statement_has_chemical_gene(statement)
            for evidence in statement.evidence:
                source_hash = evidence.get_source_hash()
                pair = (statement_hash, source_hash)
                if source_hash not in source_hashes or pair in found:
                    continue
                found.add(pair)
                if not is_chemical_gene or not evidence.text:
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
                chemical_gene_rows += 1

            if len(found) == len(gold):
                break

    print(f"curations={len(curations):,}")
    print(f"evidence_pairs={len(gold):,}")
    print(f"statement_level_skipped={statement_level:,}")
    print(f"conflicting_pairs_skipped={conflicts:,}")
    print(f"corpus_pairs_missing={len(gold) - len(found):,}")
    print(f"chemical_gene_benchmark={chemical_gene_rows:,}")
    print(f"output={output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curations", type=Path, default=CURATIONS_PATH)
    parser.add_argument(
        "--processed-statements",
        type=Path,
        default=PROCESSED_STATEMENTS_PATH,
        help="Current processed_statements.tsv.gz to scan.",
    )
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
        args.output,
        args.refresh_curations,
    )


if __name__ == "__main__":
    main()
