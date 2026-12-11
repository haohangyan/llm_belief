"""Build statement hash sets from the processed INDRA statement dump."""

import argparse
import csv
import gzip
import pickle
import sys
from pathlib import Path

from indra.statements import stmt_from_json
from indra_db.readonly_dumping.util import clean_json_loads
from tqdm import tqdm

from llm_belief.grounding import agent_has_mapping


DATA_DIRECTORY = Path("/scratch/h.yan/data")
PROCESSED_STATEMENTS_PATH = DATA_DIRECTORY / "processed_statements.tsv.gz"
FILTER_FILENAMES = {
    "gene": "gene_stmt_hashes.pkl",
    "famplex": "famplex_stmt_hashes.pkl",
    "chemical-gene": "chemical_gene_stmt_hashes.pkl",
    "gene-go": "gene_go_stmt_hashes.pkl",
    "mesh": "mesh_stmt_hashes.pkl",
    "fully-grounded": "fully_grounded_stmt_hashes.pkl",
}

GENE_NAMESPACES = {"HGNC", "UP"}
GENE_FAMILY_NAMESPACES = GENE_NAMESPACES | {"FPLX"}


def statement_has_chemical_gene(statement):
    """Return whether direct agents include a chemical and gene/family."""
    agents = [agent for agent in statement.agent_list() if agent is not None]
    return any(agent_has_mapping(agent, {"CHEBI"}) for agent in agents) and any(
        agent_has_mapping(agent, GENE_FAMILY_NAMESPACES) for agent in agents
    )


def statement_has_gene_go(statement):
    """Return whether direct agents include a gene/family and a GO term."""
    agents = [agent for agent in statement.agent_list() if agent is not None]
    return any(agent_has_mapping(agent, {"GO"}) for agent in agents) and any(
        agent_has_mapping(agent, GENE_FAMILY_NAMESPACES) for agent in agents
    )


def statement_has_mesh(statement):
    """Return whether a direct statement Agent has MeSH grounding."""
    return any(
        agent is not None and agent.db_refs.get("MESH")
        for agent in statement.agent_list()
    )


def statement_is_fully_grounded(statement):
    """Match the fully grounded filter used by the CoGEx export."""
    agents = statement.real_agent_list()
    return len(agents) >= 2 and all(
        set(agent.db_refs) - {"TEXT", "TEXT_NORM"}
        for agent in agents
    )


def statement_is_gene_only(statement, specific_only):
    """Match INDRA's gene-only filter without retaining a statement batch."""
    namespaces = GENE_NAMESPACES if specific_only else GENE_FAMILY_NAMESPACES
    for agent in statement.agent_list():
        if agent is None:
            continue
        if not agent_has_mapping(agent, namespaces):
            return False
        if any(
            not agent_has_mapping(condition.agent, namespaces)
            for condition in agent.bound_conditions
        ):
            return False
    return True


def build_statement_hashes(
    processed_statements=PROCESSED_STATEMENTS_PATH,
    filters=tuple(FILTER_FILENAMES),
    output_directory=None,
    restrict_to=None,
):
    """Scan the processed statements once and write selected hash sets."""
    processed_statements = Path(processed_statements)
    output_directory = Path(output_directory or processed_statements.parent)
    filters = tuple(filters)
    unknown = set(filters) - set(FILTER_FILENAMES)
    if unknown:
        raise ValueError(f"Unknown filters: {', '.join(sorted(unknown))}")

    hash_sets = {name: set() for name in filters}
    needs_chemical = "chemical-gene" in hash_sets
    if restrict_to:
        with Path(restrict_to).open("rb") as file:
            restricted_hashes = {int(value) for value in pickle.load(file)}
        print(f"restricted_hashes={len(restricted_hashes):,}")
    else:
        restricted_hashes = None

    csv.field_size_limit(sys.maxsize)
    with gzip.open(
        processed_statements, "rt", encoding="utf-8", newline=""
    ) as file:
        rows = tqdm(
            csv.reader(file, delimiter="\t"),
            desc="Filtering statements",
            unit="stmt",
            unit_scale=True,
        )
        for row_number, (statement_hash, statement_json) in enumerate(rows, 1):
            statement_hash = int(statement_hash)
            if (
                restricted_hashes is not None
                and statement_hash not in restricted_hashes
            ):
                continue
            statement = stmt_from_json(clean_json_loads(statement_json))
            gene_only = (
                statement_is_gene_only(statement, specific_only=True)
                if "gene" in hash_sets or "famplex" in hash_sets
                else False
            )
            if "gene" in hash_sets and gene_only:
                hash_sets["gene"].add(statement_hash)
            if (
                "famplex" in hash_sets
                and not gene_only
                and statement_is_gene_only(statement, specific_only=False)
            ):
                hash_sets["famplex"].add(statement_hash)
            chemical_gene = (
                statement_has_chemical_gene(statement)
                if needs_chemical
                else False
            )
            if "chemical-gene" in hash_sets and chemical_gene:
                hash_sets["chemical-gene"].add(statement_hash)
            if (
                "gene-go" in hash_sets
                and statement_has_gene_go(statement)
            ):
                hash_sets["gene-go"].add(statement_hash)
            if "mesh" in hash_sets and statement_has_mesh(statement):
                hash_sets["mesh"].add(statement_hash)
            if (
                "fully-grounded" in hash_sets
                and statement_is_fully_grounded(statement)
            ):
                hash_sets["fully-grounded"].add(statement_hash)
            if restricted_hashes is not None:
                restricted_hashes.discard(statement_hash)
                if not restricted_hashes:
                    break
            if row_number % 100_000 == 0:
                rows.set_postfix(
                    **{
                        name: f"{len(values):,}"
                        for name, values in hash_sets.items()
                    }
                )

    output_directory.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, hashes in hash_sets.items():
        output = output_directory / FILTER_FILENAMES[name]
        temporary_output = output.with_suffix(output.suffix + ".tmp")
        with temporary_output.open("wb") as file:
            pickle.dump(hashes, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_output.replace(output)
        outputs[name] = output
        print(f"{name}_hashes={len(hashes):,}")
        print(f"{name}_output={output}")
    return hash_sets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-statements",
        type=Path,
        default=PROCESSED_STATEMENTS_PATH,
    )
    parser.add_argument(
        "--filters",
        nargs="+",
        choices=tuple(FILTER_FILENAMES),
        default=tuple(FILTER_FILENAMES),
    )
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument(
        "--restrict-to",
        type=Path,
        help="Optional pickle of hashes to classify instead of the full dump.",
    )
    args = parser.parse_args()
    build_statement_hashes(
        args.processed_statements,
        args.filters,
        args.output_directory,
        args.restrict_to,
    )


if __name__ == "__main__":
    main()
