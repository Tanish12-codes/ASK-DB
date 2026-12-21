"""Tests for the execution-accuracy comparison (run: pytest evals/tests)."""

from decimal import Decimal

from evals.compare import compare, has_top_level_order_by, normalize_value


def test_numbers_of_different_types_match():
    assert normalize_value(3) == normalize_value(3.0) == normalize_value(Decimal("3.000"))
    assert normalize_value(0.1 + 0.2) == normalize_value(0.3)
    assert normalize_value(True) == normalize_value(1)


def test_float_tolerance_is_relative_not_absolute():
    assert normalize_value(123456.7) == normalize_value(123456.71)  # 6 significant digits
    assert normalize_value(0.000123) != normalize_value(0.000124)


def test_unordered_comparison_ignores_row_order():
    gold = [(1, "a"), (2, "b")]
    assert compare([(2, "b"), (1, "a")], gold, ordered=False) == {"ex_set": True, "ex_strict": True}


def test_ordered_comparison_checks_order():
    gold = [(1,), (2,)]
    assert compare([(2,), (1,)], gold, ordered=True) == {"ex_set": True, "ex_strict": False}


def test_duplicates_count_only_in_strict():
    assert compare([(1,), (1,)], [(1,)], ordered=False) == {"ex_set": True, "ex_strict": False}


def test_wrong_values_and_column_order_fail():
    assert not compare([(1, "b")], [(1, "a")], ordered=False)["ex_set"]
    assert not compare([("a", 1)], [(1, "a")], ordered=False)["ex_set"]
    assert not compare([], [(1,)], ordered=False)["ex_set"]


def test_nulls_and_mixed_types_sort_without_errors():
    assert compare([(None,), ("x",), (1,)], [(1,), (None,), ("x",)], ordered=False)["ex_strict"]


def test_top_level_order_by_detection():
    assert has_top_level_order_by("SELECT a FROM t ORDER BY a")
    assert not has_top_level_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a) AS s")
    assert not has_top_level_order_by("not sql at all (")
