"""Classify fully grounded statements by pipeline and agent namespaces."""

import argparse
import csv
import gzip
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

from indra.statements import stmt_from_json
from indra_db.readonly_dumping.util import clean_json_loads
from tqdm import tqdm

from llm_belief.filter_statement_hashes import (
    FILTER_FILENAMES,
    statement_is_fully_grounded,
)


PIPELINES = ("gene", "famplex", "chemical-gene", "gene-go")


def load_pickle(path):
    with path.open("rb") as file:
        return pickle.load(file)


def dump_pickle(value, path):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as file:
        pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(path)


def agent_namespace(agent):
    namespace = agent.get_grounding()[0]
    if namespace:
        return namespace
    namespaces = sorted(
        namespace
        for namespace, identifier in agent.db_refs.items()
        if namespace not in {"TEXT", "TEXT_NORM"} and identifier
    )
    return namespaces[0] if namespaces else "UNKNOWN"


def evidence_count(source_counts, statement_hash):
    if source_counts is None:
        return 0
    counts = source_counts.get(statement_hash)
    if counts is None:
        counts = source_counts.get(str(statement_hash), {})
    return sum(counts.values())


def analyze(
    processed_statements,
    hash_directory,
    output_directory,
    source_counts_path=None,
    samples_per_signature=3,
):
    hash_sets = {
        name: load_pickle(hash_directory / FILTER_FILENAMES[name])
        for name in PIPELINES
    }
    source_counts = (
        load_pickle(source_counts_path) if source_counts_path else None
    )

    fully_grounded = set()
    remaining = set()
    summary = defaultdict(lambda: [0, 0])
    pipeline_totals = Counter()
    pipeline_evidence = Counter()
    remaining_signatures = Counter()
    examples = defaultdict(list)

    csv.field_size_limit(sys.maxsize)
    with gzip.open(
        processed_statements, "rt", encoding="utf-8", newline=""
    ) as file:
        rows = tqdm(
            csv.reader(file, delimiter="\t"),
            desc="Classifying fully grounded statements",
            unit="stmt",
            unit_scale=True,
        )
        for statement_hash, statement_json in rows:
            statement_hash = int(statement_hash)
            if statement_hash in fully_grounded:
                continue
            statement = stmt_from_json(clean_json_loads(statement_json))
            if not statement_is_fully_grounded(statement):
                continue
            fully_grounded.add(statement_hash)

            memberships = [
                name
                for name, hashes in hash_sets.items()
                if statement_hash in hashes
            ]
            pipeline = "+".join(memberships) if memberships else "remaining"
            status = "processed" if memberships else "remaining"
            signature = "--".join(sorted(
                agent_namespace(agent)
                for agent in statement.real_agent_list()
            ))
            statement_type = statement.__class__.__name__
            count = evidence_count(source_counts, statement_hash)

            summary[(status, pipeline, signature, statement_type)][0] += 1
            summary[(status, pipeline, signature, statement_type)][1] += count
            pipeline_totals[pipeline] += 1
            pipeline_evidence[pipeline] += count
            if not memberships:
                remaining.add(statement_hash)
                remaining_signatures[signature] += 1
                if len(examples[signature]) < samples_per_signature:
                    examples[signature].append({
                        "statement_hash": statement_hash,
                        "namespace_signature": signature,
                        "statement_type": statement_type,
                        "statement": str(statement),
                    })

    output_directory.mkdir(parents=True, exist_ok=True)
    grounded_output = output_directory / "fully_grounded_stmt_hashes.pkl"
    remaining_output = (
        output_directory / "fully_grounded_remaining_stmt_hashes.pkl"
    )
    summary_output = output_directory / "fully_grounded_coverage.tsv"
    examples_output = (
        output_directory / "fully_grounded_remaining_examples.jsonl"
    )
    dump_pickle(fully_grounded, grounded_output)
    dump_pickle(remaining, remaining_output)

    with summary_output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow((
            "status",
            "pipeline",
            "namespace_signature",
            "statement_type",
            "statements",
            "evidence",
        ))
        for key, counts in sorted(
            summary.items(), key=lambda item: (-item[1][0], item[0])
        ):
            evidence = counts[1] if source_counts is not None else ""
            writer.writerow((*key, counts[0], evidence))

    with examples_output.open("w", encoding="utf-8") as file:
        for signature, rows in sorted(examples.items()):
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"fully_grounded={len(fully_grounded):,}")
    print(f"processed={len(fully_grounded) - len(remaining):,}")
    print(f"remaining={len(remaining):,}")
    for pipeline, count in pipeline_totals.most_common():
        message = f"{pipeline}={count:,}"
        if source_counts is not None:
            message += f" evidence={pipeline_evidence[pipeline]:,}"
        print(message)
    print("\nTop remaining namespace signatures")
    for signature, count in remaining_signatures.most_common(30):
        print(f"{signature}\t{count:,}")
    print(f"fully_grounded_output={grounded_output}")
    print(f"remaining_output={remaining_output}")
    print(f"summary_output={summary_output}")
    print(f"examples_output={examples_output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-statements", type=Path, required=True)
    parser.add_argument("--hash-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--source-counts", type=Path)
    parser.add_argument("--samples-per-signature", type=int, default=3)
    args = parser.parse_args()
    analyze(
        args.processed_statements,
        args.hash_directory,
        args.output_directory,
        args.source_counts,
        args.samples_per_signature,
    )


if __name__ == "__main__":
    main()
