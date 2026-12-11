"""Curate whether an INDRA statement is supported by its evidence."""

from indra.sources import SOURCE_INFO

from llm_belief.context import (
    get_chemical_context,
    get_go_context,
    get_go_namespace,
    get_mesh_context,
    get_mesh_entity_type,
    statement_has_chemical,
    statement_has_go,
    statement_has_mesh,
)
from llm_belief.grounding import (
    agent_has_mapping,
    get_agent_mapping,
    iter_agent_refs,
)


ERROR_CATEGORIES = (
    "entity_boundaries",
    "grounding",
    "no_relation",
    "wrong_relation",
    "act_vs_amt",
    "polarity",
    "agent_conditions",
    "mod_site",
    "hypothesis",
    "negative_result",
    "other",
)


def database_source_context(source_api):
    """Identify evidence supplied by a curated database source."""
    if SOURCE_INFO.get(source_api, {}).get("type") != "database":
        return None
    return "Evidence source type: curated database."


CURATION_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {
            "type": "string",
            "enum": ["accepted", "rejected", "uncertain"],
        },
        "reasoning": {"type": "string"},
        "error_category": {
            "anyOf": [
                {"type": "string", "enum": list(ERROR_CATEGORIES)},
                {"type": "null"},
            ]
        },
    },
    "required": ["decision", "reasoning", "error_category"],
    "additionalProperties": False,
}

_CATEGORY_LIST = "\n".join(f"- {category}" for category in ERROR_CATEGORIES)
CURATION_INSTRUCTIONS = f"""You are an expert biological curator. Decide whether an
INDRA statement is supported by its evidence sentence.

RULES
- Before deciding, identify the statement's relation type, subject, and object,
  then compare the evidence with that exact meaning.
- Validate each Agent against its raw evidence span before using its normalized
  name or ontology mapping. A mapping is an extraction hypothesis, not proof of
  identity. Short abbreviations and symbols are especially ambiguous; reject as
  grounding when the raw span has a different meaning in the sentence.
- A raw span that is only a detached property or relation fragment, such as
  "activity", "expression", "formation", or "induction", is not a complete
  biological entity. Reject it as entity_boundaries unless it explicitly names
  the same complete process or concept encoded by the Agent.
- Judge whether the evidence discusses the stated relation; positive experimental
  confirmation is not required.
- Use the hypothesis category only when speculative or prospective language
  applies to whether the stated relation itself occurs. Modal words alone are
  not sufficient; determine which claim they modify.
- Do not use hypothesis when the relation is asserted or presupposed and the
  uncertainty applies only to its mechanism, consequence, significance,
  context, or a downstream effect. An experimental purpose without an outcome
  is hypothesis only when the existence of the relation itself remains open.
- Merely stating that a relation was tested, analyzed, evaluated, measured, or
  assayed does not report an outcome. If no outcome is reported, use hypothesis.
- A relation can still be supported when the evidence says that the relation
  itself was reduced or blocked by another intervention. Evidence that A had no
  effect on B does not support either activation or inhibition; use the
  negative_result error category.
- Supporting context, including an abstract, is only for resolving identity or
  terminology. It cannot supply a relation or outcome missing from the evidence.
- A table or figure reference supports a statement only when the visible evidence
  or source-provided structured record states the relevant result. Do not invent
  an unshown result merely because the source is a curated database.
- For INDRA gene-level agents, a relation to a processed product or peptide
  identified in supporting context is the same relation to that agent. In
  particular, physical binding to such a product supports a Complex statement
  involving the corresponding gene-level agent; do not require the full-length
  precursor protein. This mapping supplies entity identity, not a relation.
- Use UniProt context to validate each entity's biological sense, not only its
  name or abbreviation. If the same text refers to a different biological
  entity, reject it with the grounding error category.
- For directed binary statements, Relation(A, B) means A affects or modifies B;
  evidence that B affects A does not match. Match the relation type exactly and
  follow TARGET MEANING when it is provided.
- A directed causal or modification statement may summarize an aggregate
  mechanism; direct biochemical contact is not required. In Phosphorylation(A,
  B), A may be an upstream cause and need not be the kinase if the evidence says
  A induces B phosphorylation.
  Compose polarity carefully: if inhibiting A blocks activation of B, A activates
  B; if A inhibits B phosphorylation, this can support Dephosphorylation(A, B).
- Treat interventions as operations on an entity, not as the entity's own causal
  sign. If inhibiting, knocking down, deleting, or losing A decreases B, this
  supports positive regulation of B by A, not Inhibition(A, B). If reducing A
  increases B, it supports negative regulation of B by A.
- In modification statements, None means the enzyme or regulator is unspecified,
  not missing. Phosphorylation(None, X) is supported when X phosphorylation is
  discussed.
- Check mutation, modification, activity, location, and site conditions when they
  are encoded in the statement. Conversely, evidence restricted to a mutant,
  deleted, inhibited, or otherwise conditioned form does not automatically
  support the corresponding unconditioned Agent.
- Use accepted when the extraction is supported, rejected when it is not, and
  uncertain only when the evidence is genuinely insufficient.
- When rejected, error_category must be one of:
{_CATEGORY_LIST}

Return only this JSON shape:
{{
  "decision": "accepted | rejected | uncertain",
  "reasoning": "short explanation",
  "error_category": "category or null"
}}"""

CHEMICAL_CURATION_INSTRUCTIONS = """CHEMICAL STATEMENT RULES
- Resolve the raw subject and object spans from the evidence before judging the
  relation. Chemical mappings in supporting context are candidates, not proof.
- Treat short names and abbreviations as ambiguous. If the evidence uses one for
  a different entity, such as a protein, genotype, diet, or virus, reject it as
  grounding; do not force it to match the candidate chemical name. This remains
  true even when an ontology mapping or canonical chemical name is supplied.
- Reject as entity_boundaries when a subject or object span is only a generic
  process or property, such as "formation", "expression", "synthesis", or
  "activity", rather than a complete mention of the stated entity.
- Interpret Activation and Inhibition from the target's semantic type. A disease
  or process can increase or decrease in occurrence or severity, but a chemical
  substance's amount, concentration, production, synthesis, secretion, or release
  is an amount change and does not by itself support Activation or Inhibition.
- Binding alone supports a Complex statement but does not by itself establish
  Activation or Inhibition.
- A parent compound, metabolite, salt, or molecular form is not automatically
  interchangeable with another form unless the supplied mapping or evidence
  supports that identity."""

GO_CURATION_INSTRUCTIONS = """GO STATEMENT RULES
- Use the namespace in GO entity context to interpret the target correctly.
- biological_process terms denote processes or outcomes. Activation and
  Inhibition mean a positive or negative effect on the process's occurrence,
  rate, or extent.
- molecular_function terms denote molecular activities or functions. Judge
  whether the evidence changes performance of that function.
- cellular_component terms denote cellular locations or structures, not
  processes or activities.
- The original extraction text must denote the same concept as the mapped GO
  term; a related marker, cell type, location, or broader process is not
  automatically equivalent."""


MESH_CURATION_INSTRUCTIONS = """MESH STATEMENT RULES
- MeSH covers different entity types, including diseases, chemicals, proteins,
  anatomy, and biological processes. Use the entity type in MeSH context.
- Use an exact INDRA ontology mapping only after the original evidence span has
  been validated. The mapping does not override a different local meaning, and
  merely related MeSH concepts are not equivalent.
- For disease or process targets, Activation and Inhibition mean a causal
  increase or decrease in occurrence, severity, or extent. Association alone
  is not sufficient."""


_PROTEIN_NAMESPACES = {"HGNC", "UP", "FPLX", "NXPFA", "IP", "PF"}


def _is_protein_agent(agent):
    return bool(agent and agent_has_mapping(agent, _PROTEIN_NAMESPACES))


def _mesh_target_type(agent):
    """Return one unambiguous MeSH semantic type for an Agent."""
    if agent is None:
        return None
    entity_types = {
        get_mesh_entity_type(agent, identifier)
        for namespace, identifier in iter_agent_refs(agent)
        if namespace == "MESH"
    }
    return next(iter(entity_types)) if len(entity_types) == 1 else None


def statement_specific_instruction(statement):
    statement_type = type(statement).__name__
    if isinstance(statement, str):
        statement_type = statement.split("(", 1)[0]

    agents = statement.agent_list() if hasattr(statement, "agent_list") else []
    subject = agents[0].name if len(agents) > 0 and agents[0] else "the subject"
    object_ = agents[1].name if len(agents) > 1 and agents[1] else "the object"
    members = ", ".join(agent.name for agent in agents if agent)
    chemical_statement = (
        not isinstance(statement, str) and statement_has_chemical(statement)
    )
    target = agents[1] if len(agents) > 1 else None
    protein_target = _is_protein_agent(target)
    chemical_target = bool(target and get_agent_mapping(target, "CHEBI"))
    go_namespace = get_go_namespace(target)
    mesh_target_type = _mesh_target_type(target)

    if go_namespace == "biological_process":
        activation_meaning = (
            f"{subject} positively regulates the biological process {object_}, "
            "increasing its occurrence, rate, or extent. This target is a "
            "process, not a protein activity, so do not apply act_vs_amt. A "
            "marker change supports the relation only when the evidence uses "
            "it as evidence that the process increased."
        )
        inhibition_meaning = (
            f"{subject} negatively regulates the biological process {object_}, "
            "reducing its occurrence, rate, or extent. This target is a process, "
            "not a protein activity, so do not apply act_vs_amt. A marker change "
            "supports the relation only when the evidence uses it as evidence "
            "that the process decreased."
        )
    elif go_namespace == "molecular_function":
        activation_meaning = (
            f"{subject} increases or enables the molecular function {object_}. "
            "The target is the GO function, not the abundance of a protein that "
            "performs it."
        )
        inhibition_meaning = (
            f"{subject} decreases or blocks the molecular function {object_}. "
            "The target is the GO function, not the abundance of a protein that "
            "performs it."
        )
    elif go_namespace == "cellular_component":
        activation_meaning = (
            f"{object_} is a cellular component or location, not an activity or "
            f"process. Accept Activation only when the evidence clearly says "
            f"{subject} positively regulates its formation, assembly, abundance, "
            "integrity, or availability. Events or stress occurring in the "
            "component do not match."
        )
        inhibition_meaning = (
            f"{object_} is a cellular component or location, not an activity or "
            f"process. Accept Inhibition only when the evidence clearly says "
            f"{subject} negatively regulates its formation, assembly, abundance, "
            "integrity, or availability. Events or stress occurring in the "
            "component do not match."
        )
    elif protein_target:
        explicit_relation = (
            f"An explicit assertion that {subject} activates {object_} supports "
            "the relation even if a downstream amount change is also reported. "
            if chemical_statement
            else ""
        )
        activation_meaning = (
            f"{subject} -> {object_} functional activity (positive regulation). "
            f"Classify by the property of {object_} that changes, not by whether "
            f"{subject} is active. {explicit_relation}Changes only to {object_} "
            "expression, abundance, "
            "protein or mRNA level, stability, or degradation are amount changes, "
            "not activity; reject them as act_vs_amt. Generic verbs such as "
            "'upregulates' do not establish activity by themselves."
        )
        explicit_relation = (
            f"An explicit assertion that {subject} inhibits {object_} supports "
            "the relation even if a downstream amount change is also reported. "
            if chemical_statement
            else ""
        )
        inhibition_meaning = (
            f"{subject} -> {object_} functional activity (negative regulation). "
            f"Classify by the property of {object_} that changes, not by whether "
            f"{subject} is active. {explicit_relation}Changes only to {object_} "
            "expression, abundance, "
            "protein or mRNA level, stability, or degradation are amount changes, "
            "not activity; reject them as act_vs_amt. Generic verbs such as "
            "'downregulates' or 'suppresses' do not establish activity by themselves."
        )
    elif chemical_target or mesh_target_type == "small_molecule":
        activation_meaning = (
            f"{subject} positively regulates a functional state or activity of "
            f"the chemical substance {object_}. A change only in its amount, "
            "concentration, production, synthesis, secretion, or release is an "
            "amount change and does not support Activation."
        )
        inhibition_meaning = (
            f"{subject} negatively regulates a functional state or activity of "
            f"the chemical substance {object_}. A change only in its amount, "
            "concentration, production, synthesis, secretion, or release is an "
            "amount change and does not support Inhibition."
        )
    elif mesh_target_type in {"disease", "biological_process", "organism"}:
        activation_meaning = (
            f"{subject} causally increases {object_}. For this "
            f"{mesh_target_type.replace('_', ' ')} target, increased occurrence, "
            "rate, severity, growth, entry, or replication can support Activation. "
            "Mere association or a marker change does not."
        )
        inhibition_meaning = (
            f"{subject} causally decreases or blocks {object_}. For this "
            f"{mesh_target_type.replace('_', ' ')} target, reduced occurrence, "
            "rate, severity, growth, entry, or replication can support Inhibition. "
            "Mere association or a marker change does not."
        )
    else:
        activation_meaning = (
            f"{subject} has a positive causal effect on the entity or event "
            f"{object_}. The evidence must identify that target itself as what "
            "increases. A change only in a related property, output, marker, or "
            "broader process does not support Activation, and mere association "
            "is insufficient."
        )
        inhibition_meaning = (
            f"{subject} has a negative causal effect on the entity or event "
            f"{object_}. The evidence must identify that target itself as what "
            "decreases or is blocked. A change only in a related property, output, "
            "marker, or broader process does not support Inhibition, and mere "
            "association is insufficient."
        )

    meanings = {
        "Activation": activation_meaning,
        "Inhibition": inhibition_meaning,
        "IncreaseAmount": (
            f"{subject} -> {object_} amount, expression, production, or stability "
            f"(positive regulation). Classify by the property of {object_} that "
            f"changes. Changes only to {object_} activation state, catalytic "
            "activity, or functional output are activity changes, not amount; "
            "reject them as act_vs_amt."
        ),
        "DecreaseAmount": (
            f"{subject} -> {object_} amount, expression, production, or stability "
            f"(negative regulation). Classify by the property of {object_} that "
            f"changes. Changes only to {object_} activation state, catalytic "
            "activity, or functional output are activity changes, not amount; "
            "reject them as act_vs_amt."
        ),
        "Complex": (
            f"Physical binding or membership in one molecular complex containing "
            f"all listed members: {members or 'the listed members'}. Order does not "
            "matter. Co-expression, co-localization, functional association, or "
            "separate binding to the same third entity does not match."
        ),
    }
    return meanings.get(statement_type)


def get_site_context(statement, evidence):
    """Return structured site metadata attached to one evidence record."""
    residue = getattr(statement, "residue", None)
    position = getattr(statement, "position", None)
    sequence = (evidence.annotations or {}).get("SEQUENCE")
    agents = statement.agent_list()
    target = agents[1] if len(agents) > 1 else None
    if not residue or not position or not target or not sequence:
        return None
    return (
        f"Source-provided site mapping for this evidence: "
        f"{target.name} {residue}{position}\n"
        f"Local sequence: {sequence}"
    )


def build_prompt(
    statement,
    evidence_text,
    abstract=None,
    uniprot_context=None,
    mesh_terms=None,
    famplex_context=None,
    site_context=None,
    source_api=None,
):
    """Build the Gemma curation prompt."""
    chemical_statement = (
        not isinstance(statement, str) and statement_has_chemical(statement)
    )
    go_statement = (
        not isinstance(statement, str) and statement_has_go(statement)
    )
    mesh_statement = (
        not isinstance(statement, str) and statement_has_mesh(statement)
    )
    instructions = CURATION_INSTRUCTIONS
    chemical_context = ""
    go_context = ""
    mesh_entity_context = ""
    if chemical_statement:
        instructions += f"\n\n{CHEMICAL_CURATION_INSTRUCTIONS}"
        chemical_context = get_chemical_context(statement) or ""
    if go_statement:
        instructions += f"\n\n{GO_CURATION_INSTRUCTIONS}"
        go_context = get_go_context(statement) or ""
    if mesh_statement:
        instructions += f"\n\n{MESH_CURATION_INSTRUCTIONS}"
        mesh_entity_context = get_mesh_context(statement) or ""
    abstract_context = f"Abstract:\n{abstract}" if abstract else ""
    entity_context = uniprot_context or ""
    family_context = famplex_context or ""
    publication_mesh_context = (
        f"MeSH terms: {', '.join(mesh_terms)}" if mesh_terms else ""
    )
    source_context = database_source_context(source_api) or ""
    context_parts = [
        abstract_context,
        publication_mesh_context,
        chemical_context,
        go_context,
        mesh_entity_context,
        entity_context,
        family_context,
        source_context,
    ]
    context_parts = [part for part in context_parts if part]
    supporting_context = (
        "SUPPORTING CONTEXT\n" + "\n".join(context_parts)
        if context_parts
        else ""
    )
    target_meaning = statement_specific_instruction(statement)
    target_section = (
        f"TARGET MEANING\n{target_meaning}" if target_meaning else ""
    )
    evidence = (
        f"{evidence_text}\n{site_context}"
        if site_context
        else evidence_text
    )
    return f"""{instructions}

{supporting_context}

STATEMENT
{statement}

{target_section}

EVIDENCE
{evidence}"""


def curate(
    client,
    statement,
    evidence_text,
    abstract=None,
    uniprot_context=None,
    mesh_terms=None,
    famplex_context=None,
    site_context=None,
    source_api=None,
):
    """Run one AI curation and return its structured decision."""
    prompt = build_prompt(
        statement,
        evidence_text,
        abstract,
        uniprot_context,
        mesh_terms,
        famplex_context,
        site_context,
        source_api,
    )
    result, metadata = client.complete_json(
        [{"role": "user", "content": prompt}],
        name="indra_curation",
        schema=CURATION_SCHEMA,
    )

    decision = result.get("decision")
    if decision not in {"accepted", "rejected", "uncertain"}:
        raise ValueError(f"Invalid curation decision: {decision!r}")

    if decision == "rejected" and result.get("error_category") not in ERROR_CATEGORIES:
        raise ValueError("A rejected result must contain a valid error_category")

    return {
        "decision": decision,
        "reasoning": result.get("reasoning", ""),
        "error_category": result.get("error_category"),
        "model": client.model,
        **metadata,
    }
