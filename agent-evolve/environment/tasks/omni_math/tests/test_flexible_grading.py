import pytest

from environment.tasks.omni_math.env import _answers_equivalent


def test_normalized_exact_match_still_passes():
    assert _answers_equivalent(r"\boxed{42}", "42") == (True, "normalized_exact")


def test_decimal_and_fraction_are_equivalent():
    assert _answers_equivalent("0.5", r"\frac{1}{2}") == (True, "numeric_equivalent")


def test_simple_assignment_value_is_equivalent():
    correct, method = _answers_equivalent("x = 2", "2")

    assert correct
    assert method in {"numeric_equivalent", "sympy_equivalent"}


def test_symbolic_expression_equivalence_when_sympy_is_available():
    pytest.importorskip("sympy")

    correct, method = _answers_equivalent("(a+b)^2", "a^2 + 2*a*b + b^2")

    assert correct
    assert method == "sympy_equivalent"
