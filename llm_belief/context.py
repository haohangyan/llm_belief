"""Optional entity and publication context for curation."""

import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from urllib.parse import urlencode
from urllib.request import urlopen

from tqdm import tqdm

from llm_belief.grounding import (
    get_agent_mapping,
    iter_agent_refs,
)
from llm_belief.locations import (
    INDRA_DB_LITE_PATH,
    UNIPROT_CACHE_PATH,
)


def statement_has_chemical(statement):
    """Return whether a direct statement agent maps to ChEBI."""
    return any(
        agent is not None and get_agent_mapping(agent, "CHEBI")
        for agent in statement.agent_list()
    )


def statement_has_go(statement):
    """Return whether a direct statement agent maps to GO."""
    return any(
        agent is not None and get_agent_mapping(agent, "GO")
        for agent in statement.agent_list()
    )


def statement_has_mesh(statement):
    """Return whether a direct statement agent has MeSH grounding."""
    return any(
        agent is not None and agent.db_refs.get("MESH")
        for agent in statement.agent_list()
    )


def get_go_namespace(agent):
    """Return the GO namespace for an agent, if available."""
    mapping = get_agent_mapping(agent, "GO") if agent is not None else None
    if not mapping:
        return None
    from indra.databases import go_client

    go_id = mapping[1]
    go_id = go_id if go_id.startswith("GO:") else f"GO:{go_id}"
    return go_client.get_namespace(go_id)


def get_go_context(statement):
    """Return ontology context for GO-grounded statement agents."""
    from indra.databases import go_client

    lines = []
    seen = set()
    for agent in statement.agent_list():
        mapping = get_agent_mapping(agent, "GO") if agent is not None else None
        if not mapping:
            continue
        go_id = mapping[1]
        go_id = go_id if go_id.startswith("GO:") else f"GO:{go_id}"
        if go_id in seen:
            continue
        seen.add(go_id)

        lines.extend([
            f"- Statement agent: {agent.name}",
            f"  Original text: {agent.db_refs.get('TEXT', agent.name)}",
            f"  GO ID: {go_id}",
            f"  Official label: {go_client.get_go_label(go_id) or agent.name}",
            f"  Namespace: {get_go_namespace(agent) or 'unknown'}",
        ])

    if not lines:
        return None
    return """GO ENTITY CONTEXT
Use the original text and ontology mapping to verify the entity's meaning. This
context identifies the entity but does not establish the stated relation.

""" + "\n".join(lines)


def get_chemical_context(statement):
    """Return local ChEBI-based entity context for chemical agents."""
    from indra.databases import drugbank_client

    try:
        from indra.databases import chebi_client
    except ImportError:
        chebi_client = None

    lines = []
    seen = set()
    for agent in statement.agent_list():
        mapping = (
            get_agent_mapping(agent, "CHEBI") if agent is not None else None
        )
        if not mapping:
            continue
        chebi_id = mapping[1]
        chebi_id = (
            chebi_id if chebi_id.startswith("CHEBI:") else f"CHEBI:{chebi_id}"
        )
        if chebi_id in seen:
            continue
        seen.add(chebi_id)

        lines.append(f"- Statement agent: {agent.name} [{chebi_id}]")
        chebi_name = (
            chebi_client.get_chebi_name_from_id(chebi_id)
            if chebi_client
            else None
        )
        if chebi_name and chebi_name.casefold() != agent.name.casefold():
            lines.append(f"  ChEBI name: {chebi_name}")

        drugbank_id = agent.db_refs.get("DRUGBANK")
        candidate_names = list(
            dict.fromkeys(
                name
                for name in (
                    agent.db_refs.get("TEXT"),
                    agent.db_refs.get("TEXT_NORM"),
                    drugbank_client.get_drugbank_name(drugbank_id)
                    if drugbank_id
                    else None,
                )
                if name and name.casefold() != agent.name.casefold()
            )
        )
        if candidate_names:
            lines.append(
                "  Candidate names in the extraction/databases: "
                + ", ".join(candidate_names)
            )

        identifiers = []
        for namespace, identifier in (
            ("PubChem", agent.db_refs.get("PUBCHEM")),
            ("ChEMBL", agent.db_refs.get("CHEMBL")),
            ("DrugBank", drugbank_id),
        ):
            if identifier:
                identifiers.append(f"{namespace}:{identifier}")
        if identifiers:
            lines.append("  Cross-references: " + ", ".join(identifiers))

    if not lines:
        return None
    return """CHEMICAL ENTITY CONTEXT
These are candidate entity mappings, not proof of entity identity or evidence
for the relation. First determine what the original extraction text means in
the evidence. Reject grounding when that text denotes a different entity.

""" + "\n".join(lines)


def _format_mapping(mapping):
    """Format an ontology mapping without repeating its namespace."""
    namespace, identifier = mapping
    prefix = f"{namespace}:"
    return identifier if identifier.startswith(prefix) else prefix + identifier


def get_mesh_entity_type(agent, mesh_id):
    """Return a MeSH Agent's type, preferring exact cross-ontology mappings."""
    from indra.ontology.bio import bio_ontology

    for namespace, entity_type in (
        ("HGNC", "human_gene_protein"),
        ("UP", "human_gene_protein"),
        ("FPLX", "protein_family_complex"),
        ("CHEBI", "small_molecule"),
    ):
        if get_agent_mapping(agent, namespace):
            return entity_type

    go_mapping = get_agent_mapping(agent, "GO")
    if go_mapping:
        return bio_ontology.get_type(*go_mapping) or "biological_process"
    return bio_ontology.get_type("MESH", mesh_id) or "other"


def get_mesh_context(statement):
    """Return labels, types, and INDRA mappings for MeSH Agents."""
    from indra.ontology.bio import bio_ontology

    lines = []
    seen = set()
    for agent in statement.agent_list():
        if agent is None:
            continue
        for namespace, mesh_id in iter_agent_refs(agent):
            if namespace != "MESH" or mesh_id in seen:
                continue
            seen.add(mesh_id)
            name = bio_ontology.get_name("MESH", mesh_id) or agent.name
            entity_type = get_mesh_entity_type(agent, mesh_id)
            mappings = []
            for target in ("CHEBI", "GO", "FPLX", "HGNC", "UP"):
                mapping = get_agent_mapping(agent, target)
                if mapping:
                    mappings.append(_format_mapping(mapping))
            lines.extend([
                f"- Statement agent: {agent.name}",
                f"  Original text: {agent.db_refs.get('TEXT', agent.name)}",
                f"  MeSH ID: {mesh_id}",
                f"  Official label: {name}",
                f"  Entity type: {entity_type}",
            ])
            if mappings:
                lines.append(f"  INDRA ontology mapping: {', '.join(mappings)}")

    if not lines:
        return None
    return """MESH ENTITY CONTEXT
The label, entity type, and ontology mappings describe the assigned grounding.
They do not prove that the raw evidence span denotes that entity and do not
establish the stated relation. Validate the original text in the evidence first.

""" + "\n".join(lines)


def _mesh_id(mesh_num, is_concept):
    prefix = "C" if is_concept else "D"
    # mesh_num < 66332 and < 588418 use the old six-digit format.
    width = 6 if mesh_num < (588418 if is_concept else 66332) else 9
    return f"{prefix}{mesh_num:0{width}d}"


def load_mesh_terms(pmids):
    if not INDRA_DB_LITE_PATH.exists():
        return {}

    pmids = {int(pmid) for pmid in pmids if pmid}
    if not pmids:
        return {}

    uri = f"file:{INDRA_DB_LITE_PATH}?mode=ro"
    with sqlite3.connect(uri, uri=True) as source:
        source.execute("CREATE TEMP TABLE wanted_pmids (pmid INTEGER PRIMARY KEY)")
        source.executemany(
            "INSERT INTO wanted_pmids VALUES (?)", ((pmid,) for pmid in pmids)
        )
        rows = source.execute("""
            SELECT pmid_num, mesh_num, is_concept
            FROM mesh_pmids
            JOIN wanted_pmids ON pmid_num = wanted_pmids.pmid
        """)

        from indra.databases.mesh_client import mesh_id_to_name

        terms_by_pmid = {pmid: [] for pmid in pmids}
        for pmid, mesh_num, is_concept in rows:
            mesh_id = _mesh_id(mesh_num, is_concept)
            terms_by_pmid[pmid].append(mesh_id_to_name.get(mesh_id, mesh_id))

    return dict(
        (pmid, list(dict.fromkeys(terms)))
        for pmid, terms in terms_by_pmid.items()
    )


def _candidate_genes(statement):
    from indra.databases import hgnc_client

    names = []
    for agent in statement.agent_list():
        if not agent or get_agent_mapping(agent, "FPLX"):
            continue
        hgnc_mapping = get_agent_mapping(agent, "HGNC")
        up_mapping = get_agent_mapping(agent, "UP")
        if not hgnc_mapping and not up_mapping:
            continue
        name = (
            hgnc_client.get_hgnc_name(hgnc_mapping[1])
            if hgnc_mapping
            else agent.name
        ) or agent.name
        if name and re.fullmatch(r"[A-Za-z0-9-]{2,20}", name):
            names.append(name.upper())
    return list(dict.fromkeys(names))


def _protein_description_names(description):
    names = []
    recommended = description.get("recommendedName", {})
    names.append(recommended.get("fullName", {}).get("value"))
    names.extend(
        name.get("value") for name in recommended.get("shortNames", [])
    )
    for alternative in description.get("alternativeNames", []):
        names.append(alternative.get("fullName", {}).get("value"))
        names.extend(
            name.get("value")
            for name in alternative.get("shortNames", [])
        )
    return list(dict.fromkeys(name for name in names if name))


def _fetch_uniprot(gene):
    params = urlencode({
        "query": f"gene:{gene}",
        "format": "json",
        "limit": 1,
        "fields": "gene_names,protein_name,cc_function",
    })
    with urlopen(
        f"https://rest.uniprot.org/uniprotkb/search?{params}", timeout=3.5
    ) as response:
        results = json.load(response).get("results", [])

    if not results:
        return {"error": f"No UniProt entry found for gene: {gene}"}

    result = results[0]
    gene_names = []
    for item in result.get("genes", []):
        for key in ("geneName", "synonyms", "orderedLocusNames", "orfNames"):
            values = [item.get(key)] if key == "geneName" else item.get(key, [])
            gene_names.extend(
                value["value"] for value in values if value and value.get("value")
            )

    description = result.get("proteinDescription", {})
    protein_names = _protein_description_names(description)
    processed_products = []
    for product in description.get("contains", []):
        processed_products.extend(_protein_description_names(product))
    function = next(
        (
            comment.get("texts", [{}])[0].get("value")
            for comment in result.get("comments", [])
            if comment.get("commentType") == "FUNCTION" and comment.get("texts")
        ),
        None,
    )
    return {
        "gene_name": gene_names[0] if gene_names else gene,
        "gene_synonyms": list(dict.fromkeys(gene_names)),
        "protein_names": protein_names,
        "processed_products": list(dict.fromkeys(processed_products)),
        "function": function,
    }


_UNIPROT_ENTRIES = None


def _load_uniprot_entries():
    global _UNIPROT_ENTRIES
    if _UNIPROT_ENTRIES is not None:
        return _UNIPROT_ENTRIES

    started = time.perf_counter()
    tqdm.write(f"[uniprot] loading cache from {UNIPROT_CACHE_PATH}")
    UNIPROT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(UNIPROT_CACHE_PATH) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS entries (gene TEXT PRIMARY KEY, data TEXT)"
        )
        _UNIPROT_ENTRIES = {
            gene: json.loads(data)
            for gene, data in connection.execute("SELECT gene, data FROM entries")
        }
    tqdm.write(
        f"[uniprot] loaded={len(_UNIPROT_ENTRIES):,} "
        f"elapsed={time.perf_counter() - started:.1f}s"
    )
    return _UNIPROT_ENTRIES


def _fetch_safely(gene):
    try:
        return gene, _fetch_uniprot(gene)
    except Exception as error:
        return gene, {"error": str(error)}


def _add_missing_uniprot(genes, entries):
    missing = {
        gene
        for gene in genes
        if gene not in entries
        or (
            not entries[gene].get("error")
            and "processed_products" not in entries[gene]
        )
    }
    tqdm.write(
        f"[uniprot] genes={len(genes):,} "
        f"cached={len(genes) - len(missing):,} missing={len(missing):,}"
    )
    if not missing:
        return

    started = time.perf_counter()
    saved = 0
    failed = 0
    pending = []
    with (
        ThreadPoolExecutor(max_workers=min(16, len(missing))) as pool,
        sqlite3.connect(UNIPROT_CACHE_PATH) as connection,
    ):
        futures = [pool.submit(_fetch_safely, gene) for gene in missing]
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Fetching UniProt",
            unit="gene",
        ):
            gene, data = future.result()
            entries[gene] = data
            if data.get("error"):
                failed += 1
                continue
            pending.append((gene, json.dumps(data)))
            saved += 1
            if len(pending) >= 100:
                connection.executemany(
                    "INSERT OR REPLACE INTO entries VALUES (?, ?)", pending
                )
                connection.commit()
                pending.clear()
        if pending:
            connection.executemany(
                "INSERT OR REPLACE INTO entries VALUES (?, ?)", pending
            )
            connection.commit()
    tqdm.write(
        f"[uniprot] saved={saved:,} failed={failed:,} "
        f"elapsed={time.perf_counter() - started:.1f}s"
    )


def _strip_pubmed_citations(text):
    text = re.sub(r"\s*\((?:PubMed:[0-9]+(?:,\s*PubMed:[0-9]+)*)\)\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _format_uniprot_context(genes, entries):
    lines = []
    for gene in genes:
        data = entries.get(gene, {})
        if data.get("error"):
            continue
        symbol = data.get("gene_name") or "Unknown"
        gene_synonyms = ", ".join(data.get("gene_synonyms", [])[:12]) or symbol
        protein_names = ", ".join(data.get("protein_names", [])[:8]) or "N/A"
        processed_products = ", ".join(
            data.get("processed_products", [])[:20]
        )
        function = data.get("function")
        function = _strip_pubmed_citations(function) if function else "N/A"
        product_context = (
            f"  INDRA agent mapping: In this statement, {symbol} represents "
            "this precursor and its processed products/peptides. Evidence "
            "naming one of these products counts as naming the "
            f"{symbol} agent: {processed_products}\n"
            if processed_products
            else ""
        )
        lines.append(
            f"- {symbol}\n"
            "  Match note: First UniProt search hit for the queried token "
            "(limit=1); may be a non-exact match.\n"
            f"  Gene names/synonyms: {gene_synonyms}\n"
            f"  Protein names/synonyms: {protein_names}\n"
            f"{product_context}"
            f"  Function: {function}"
        )

    has_processed_products = any(
        entries.get(gene, {}).get("processed_products") for gene in genes
    )
    product_mapping = ""
    if has_processed_products:
        product_mapping = """INDRA PROCESSED-PRODUCT MAPPING (authoritative for entity matching)
When an entry below lists processed products of a gene-level statement agent,
an evidence mention of one of those products or its unambiguous abbreviation
counts as a mention of that agent. This mapping establishes entity identity
only; it does not establish the relation.

"""
    context_guidance = (
        "Treat the processed-product mappings below as authoritative for "
        "INDRA entity matching. Other UniProt fields are tentative context."
        if has_processed_products
        else "This may not refer to the exact entity mentioned in the evidence; "
        "use it only as tentative grounding context."
    )

    return f"""{product_mapping}ENTITY NORMALIZATION CONTEXT (UniProt)
Queried gene tokens from statement: {', '.join(genes)}
For each token, we attached ONLY the first UniProt search result (query: gene:<token>, limit=1).
{context_guidance}
Do not infer relations not present in the evidence.

{chr(10).join(lines)}"""


def load_uniprot_contexts(statements):
    """Build CuraTogether-style UniProt context, keyed by statement hash."""
    genes_by_hash = {
        statement.get_hash(): _candidate_genes(statement) for statement in statements
    }
    entries = _load_uniprot_entries()
    genes = {gene for names in genes_by_hash.values() for gene in names}
    _add_missing_uniprot(genes, entries)
    return {
        statement_hash: _format_uniprot_context(genes, entries) if genes else None
        for statement_hash, genes in genes_by_hash.items()
    }


def load_processed_product_genes(statements):
    """Return processed-product genes for each statement hash."""
    genes_by_hash = {
        statement.get_hash(): _candidate_genes(statement) for statement in statements
    }
    entries = _load_uniprot_entries()
    genes = {gene for names in genes_by_hash.values() for gene in names}
    _add_missing_uniprot(genes, entries)
    return {
        statement_hash: {
            gene: entries[gene]["processed_products"]
            for gene in statement_genes
            if entries.get(gene, {}).get("processed_products")
        }
        for statement_hash, statement_genes in genes_by_hash.items()
    }


def get_uniprot_context(statement):
    """Return UniProt context for one statement."""
    return load_uniprot_contexts([statement]).get(statement.get_hash())


@lru_cache(maxsize=None)
def _famplex_type(famplex_id):
    from indra.ontology.bio import bio_ontology

    isa_members = list(
        bio_ontology.parent_rel("FPLX", famplex_id, {"isa"})
    )
    partof_members = list(
        bio_ontology.parent_rel("FPLX", famplex_id, {"partof"})
    )
    if partof_members and not isa_members:
        entity_type = "protein complex"
    elif isa_members and not partof_members:
        entity_type = "protein family"
    elif isa_members and partof_members:
        entity_type = "protein family/complex"
    else:
        entity_type = "FamPlex entity"
    return entity_type


def _gilda_groundings(evidence_text):
    import gilda

    groundings = []
    for annotation in gilda.annotate(
        evidence_text, namespaces=["HGNC", "FPLX"]
    ):
        term = annotation.matches[0].term
        groundings.append((annotation.text, term.db, str(term.id)))
    return groundings


def _mentioned_famplex_members(famplex_id, groundings):
    from indra.ontology.bio import bio_ontology

    members = []
    seen = set()
    for text, namespace, identifier in groundings:
        grounding = (namespace, identifier)
        if (
            grounding != ("FPLX", famplex_id)
            and grounding not in seen
            and bio_ontology.isa_or_partof(
                namespace, identifier, "FPLX", famplex_id
            )
        ):
            seen.add(grounding)
            name = bio_ontology.get_name(namespace, identifier) or identifier
            members.append(
                f"{text or name} -> {name} [{namespace}:{identifier}]"
            )
    return members


def _format_famplex_context(statement, evidence_text):
    famplex_agents = []
    for agent in statement.agent_list():
        mapping = (
            get_agent_mapping(agent, "FPLX") if agent is not None else None
        )
        if mapping:
            famplex_agents.append((agent.name, mapping[1]))
        if agent is not None:
            for condition in agent.bound_conditions:
                bound = condition.agent
                mapping = get_agent_mapping(bound, "FPLX")
                if mapping:
                    famplex_agents.append((bound.name, mapping[1]))
    if not famplex_agents:
        return None

    evidence_groundings = _gilda_groundings(evidence_text)
    lines = []
    has_member_match = False
    for name, famplex_id in famplex_agents:
        entity_type = _famplex_type(famplex_id)
        lines.append(f"- {name} [FPLX:{famplex_id}]: {entity_type}")
        members = _mentioned_famplex_members(
            famplex_id, evidence_groundings
        )
        if members:
            has_member_match = True
            lines.append(
                "  Evidence mentions narrower ontology member(s): "
                + "; ".join(members)
            )

    rule = ""
    if has_member_match:
        rule = (
            "\nEvidence about only a listed member does not support the whole "
            "family or complex; reject it as entity_boundaries."
        )
    return "FAMPLEX ENTITIES\n" + "\n".join(lines) + rule


def get_famplex_context(statement, evidence_text):
    """Return FamPlex context for one statement."""
    return _format_famplex_context(statement, evidence_text)
