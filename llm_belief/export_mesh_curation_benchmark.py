"""Export human-curated evidence for statements with MeSH Agents."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from llm_belief.context import statement_has_mesh
from llm_belief.data import iter_tsv_statements
from llm_belief.export_chemical_curation_benchmark import (
    _get_gold,
    _load_curations,
)
from llm_belief.grounding import iter_agent_refs
from llm_belief.locations import CURATIONS_PATH, PROCESSED_STATEMENTS_PATH


def export_benchmark(curations_path, processed_statements, output, refresh=False):
    """Write curated evidence for statements containing a MeSH Agent."""
    curations = _load_curations(curations_path, refresh)
    gold, statement_level, conflicts = _get_gold(curations)
    targets_by_statement = defaultdict(set)
    for statement_hash, source_hash in gold:
        targets_by_statement[statement_hash].add(source_hash)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending_statements = set(targets_by_statement)
    mesh_statements = set()
    mesh_pairs = set()
    mesh_types = Counter()
    found = set()
    rows_written = 0
    without_text = 0
    with output.open("w", encoding="utf-8") as file:
        statements = tqdm(
            iter_tsv_statements(processed_statements, pending_statements),
            desc="Matching curated MeSH evidence",
            unit="stmt",
            unit_scale=True,
        )
        for statement_hash, statement in statements:
            source_hashes = targets_by_statement[statement_hash]
            if not statement_has_mesh(statement):
                pending_statements.discard(statement_hash)
                continue
            if statement_hash not in mesh_statements:
                from indra.ontology.bio import bio_ontology

                mesh_statements.add(statement_hash)
                for agent in statement.agent_list():
                    if agent is None:
                        continue
                    for namespace, mesh_id in iter_agent_refs(agent):
                        if namespace == "MESH":
                            mesh_types[
                                bio_ontology.get_type("MESH", mesh_id) or "other"
                            ] += 1
            mesh_pairs.update(
                (statement_hash, source_hash) for source_hash in source_hashes
            )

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

            if all(
                (statement_hash, source_hash) in found
                for source_hash in source_hashes
            ):
                pending_statements.discard(statement_hash)

    print(f"curations={len(curations):,}")
    print(f"evidence_pairs={len(gold):,}")
    print(f"statement_level_skipped={statement_level:,}")
    print(f"conflicting_pairs_skipped={conflicts:,}")
    print(f"mesh_curated_statements={len(mesh_statements):,}")
    print(f"mesh_evidence_pairs={len(mesh_pairs):,}")
    print(f"mesh_pairs_missing={len(mesh_pairs) - len(found):,}")
    print(f"evidence_without_text={without_text:,}")
    print(f"mesh_benchmark={rows_written:,}")
    print("mesh_types=" + json.dumps(mesh_types, sort_keys=True))
    print(f"output={output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curations", type=Path, default=CURATIONS_PATH)
    parser.add_argument(
        "--processed-statements",
        type=Path,
        default=PROCESSED_STATEMENTS_PATH,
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
