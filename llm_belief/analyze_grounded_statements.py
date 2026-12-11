"""Summarize a statement hash set by entity category and statement type."""

import argparse
import csv
import gzip
import pickle
import sys
from collections import Counter
from pathlib import Path

from indra.statements import stmt_from_json
from indra_db.readonly_dumping.util import clean_json_loads
from tqdm import tqdm

from llm_belief.grounding import get_agent_mapping


NAMESPACE_CATEGORIES = {
    "HGNC": "gene",
    "UP": "gene",
    "EGID": "gene",
    "FPLX": "famplex",
    "CHEBI": "chemical",
    "CHEMBL": "chemical",
    "PUBCHEM": "chemical",
    "DRUGBANK": "chemical",
    "HMDB": "chemical",
    "CAS": "chemical",
    "GO": "go",
}

MAPPED_CATEGORIES = (
    ("FPLX", "famplex"),
    ("HGNC", "gene"),
    ("UP", "gene"),
    ("CHEBI", "chemical"),
    ("GO", "go"),
)


def agent_category(agent):
    for namespace, category in MAPPED_CATEGORIES:
        if get_agent_mapping(agent, namespace):
            return category

    namespace, identifier = agent.get_grounding()
    if not namespace:
        namespaces = sorted(
            namespace
            for namespace, identifier in agent.db_refs.items()
            if namespace not in {"TEXT", "TEXT_NORM"} and identifier
        )
        namespace = namespaces[0] if namespaces else "UNKNOWN"
    if namespace == "MESH":
        from indra.ontology.bio import bio_ontology

        mesh_type = bio_ontology.get_type("MESH", identifier) or "other"
        return f"mesh_{mesh_type}"
    if namespace == "MIRBASE":
        return "mirna_precursor"
    if namespace == "MIRBASEM":
        return "mirna_mature"
    if namespace in {"PF", "IP", "NXPFA"}:
        return "protein_family"
    if namespace == "UPPRO":
        return "protein_product"
    return NAMESPACE_CATEGORIES.get(namespace, namespace.lower())


def analyze(processed_statements, statement_hashes, top):
    with statement_hashes.open("rb") as file:
        pending = set(pickle.load(file))
    requested = len(pending)
    categories = Counter()

    csv.field_size_limit(sys.maxsize)
    with gzip.open(
        processed_statements, "rt", encoding="utf-8", newline=""
    ) as file:
        rows = tqdm(
            csv.reader(file, delimiter="\t"),
            desc="Classifying statements",
            unit="stmt",
            unit_scale=True,
        )
        for statement_hash, statement_json in rows:
            statement_hash = int(statement_hash)
            if statement_hash not in pending:
                continue
            statement = stmt_from_json(clean_json_loads(statement_json))
            pending.remove(statement_hash)
            category = "--".join(sorted(
                agent_category(agent)
                for agent in statement.real_agent_list()
            ))
            categories[category] += 1
            if not pending:
                break

    print(f"requested={requested:,}")
    print(f"matched={requested - len(pending):,}")
    print(f"missing={len(pending):,}")

    print("\nEntity categories")
    for category, count in categories.most_common(top):
        print(f"{category}\t{count:,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-statements", type=Path, required=True)
    parser.add_argument("--statement-hashes", type=Path, required=True)
    parser.add_argument(
        "--top",
        type=int,
        default=50,
        help="Number of rows to show in each summary",
    )
    args = parser.parse_args()
    analyze(args.processed_statements, args.statement_hashes, args.top)


if __name__ == "__main__":
    main()
