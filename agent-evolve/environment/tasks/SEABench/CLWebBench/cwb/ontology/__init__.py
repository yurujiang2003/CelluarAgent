"""Shopping world ontology: layered property namespaces + rule engine.

Phase 1 ships the schema loader and catalog validator. Phases 2+ fill in the
predicate / rule / pricing interpreter.
"""

from cwb.ontology.schema import (
    Ontology,
    OntologyValidationError,
    load_ontology,
    validate_catalog,
)
from cwb.ontology.predicates import Predicate, World, all_predicates, lookup
from cwb.ontology.rules import (
    EffectKind,
    Rule,
    RuleBundle,
    RuleEffect,
    RuleKind,
    RuleScope,
    RuleTrigger,
    build_rulebundle,
)

__all__ = [
    "Ontology",
    "OntologyValidationError",
    "load_ontology",
    "validate_catalog",
    "Predicate",
    "World",
    "all_predicates",
    "lookup",
    "Rule",
    "RuleBundle",
    "RuleEffect",
    "RuleKind",
    "RuleScope",
    "RuleTrigger",
    "EffectKind",
    "build_rulebundle",
]
