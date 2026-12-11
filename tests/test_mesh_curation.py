from indra.statements import Activation, Agent

from llm_belief.context import get_mesh_context
from llm_belief.curation import (
    CURATION_INSTRUCTIONS,
    statement_specific_instruction,
)


def test_mesh_context_prefers_cross_ontology_type():
    melanin = Agent(
        "Melanin",
        db_refs={
            "TEXT": "melanin",
            "MESH": "D008543",
            "CHEBI": "CHEBI:89634",
        },
    )
    context = get_mesh_context(Activation(Agent("drug"), melanin))

    assert "Entity type: small_molecule" in context
    assert "INDRA ontology mapping: CHEBI:89634" in context
    assert "CHEBI:CHEBI:" not in context


def test_chemical_target_amount_is_not_activation():
    statement = Activation(
        Agent("drug", db_refs={"CHEBI": "CHEBI:1"}),
        Agent(
            "metabolite",
            db_refs={"CHEBI": "CHEBI:2", "MESH": "D008543"},
        ),
    )

    meaning = statement_specific_instruction(statement)

    assert "amount change" in meaning
    assert "does not support Activation" in meaning


def test_mesh_disease_target_keeps_event_semantics():
    statement = Activation(
        Agent("cause"),
        Agent("disease", db_refs={"MESH": "D009369"}),
    )

    meaning = statement_specific_instruction(statement)

    assert "disease target" in meaning
    assert "increased occurrence" in meaning


def test_intervention_direction_rule_is_explicit():
    assert "knocking down" in CURATION_INSTRUCTIONS
    assert "not Inhibition(A, B)" in CURATION_INSTRUCTIONS


def test_generic_target_requires_the_target_itself_to_change():
    meaning = statement_specific_instruction(
        Activation(Agent("cause"), Agent("generic target"))
    )

    assert "target itself" in meaning
    assert "related property, output, marker" in meaning
