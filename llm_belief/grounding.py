"""Small helpers for reusing INDRA ontology mappings."""

from functools import lru_cache


def iter_agent_refs(agent):
    """Yield non-text grounding pairs from an INDRA Agent."""
    for namespace, identifiers in agent.db_refs.items():
        if namespace in {"TEXT", "TEXT_NORM"} or not identifiers:
            continue
        if not isinstance(identifiers, (list, tuple)):
            identifiers = [identifiers]
        for identifier in identifiers:
            if isinstance(identifier, (list, tuple)):
                identifier = identifier[0]
            if identifier:
                yield namespace, str(identifier)


@lru_cache(maxsize=None)
def map_ref(namespace, identifier, target_namespace):
    """Return INDRA's unique ontology mapping to a target namespace."""
    if namespace == target_namespace:
        return namespace, identifier
    from indra.ontology.bio import bio_ontology

    return bio_ontology.map_to(namespace, identifier, target_namespace)


def get_agent_mapping(agent, target_namespace):
    """Return a unique direct or ontology-mapped Agent grounding."""
    direct = {
        (namespace, identifier)
        for namespace, identifier in iter_agent_refs(agent)
        if namespace == target_namespace
    }
    if len(direct) == 1:
        return next(iter(direct))
    if direct:
        return None

    mappings = {
        mapping
        for namespace, identifier in iter_agent_refs(agent)
        if (mapping := map_ref(namespace, identifier, target_namespace))
    }
    return next(iter(mappings)) if len(mappings) == 1 else None


def agent_has_mapping(agent, namespaces):
    """Return whether an Agent maps uniquely to any requested namespace."""
    return any(get_agent_mapping(agent, namespace) for namespace in namespaces)
