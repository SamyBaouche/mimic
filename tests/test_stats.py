from mimic.extract import FieldSpec, schema_for, schema_problems
from mimic.stats import fmt, paired_difference, ratio_ci, share_ci


def test_interval_contains_the_value_and_narrows_with_more_documents():
    small = ratio_ci([9, 10, 8, 10], [10, 10, 10, 10])
    assert small["low"] <= 0.925 <= small["high"]
    big = ratio_ci([9, 10, 8, 10] * 25, [10] * 100)
    assert big["high"] - big["low"] < small["high"] - small["low"]
    assert ratio_ci([1], [1]) is None  # one document says nothing about spread


def test_share_and_format():
    ci = share_ci([True] * 9 + [False])
    assert 0.6 <= ci["low"] <= 0.9 and ci["high"] == 1.0
    assert fmt(0.9, ci).startswith("90.0% (95% CI ")
    assert fmt(None, None) == "-"


def test_paired_difference_tells_luck_from_a_real_gap():
    a = [0.8, 0.9, 1.0, 0.8, 0.9] * 10
    assert paired_difference(a, [x + 0.1 for x in a])["real"]
    noisy = [x + (0.1 if i % 2 else -0.1) for i, x in enumerate(a)]
    assert not paired_difference(a, noisy)["real"]


def test_schema_problems():
    specs = [
        FieldSpec("total", "Total", "number"),
        FieldSpec("cat", "Category", "option", options=["A", "B"]),
    ]
    schema = schema_for(specs)
    good = {"total": {"value": "1", "confidence": 0.9}, "cat": {"value": "A", "confidence": 1}}
    assert schema_problems(good, schema) == []
    bad = {"cat": {"value": "Z", "confidence": 2}, "extra": 1}
    problems = schema_problems(bad, schema)
    assert "missing total" in problems and "extra extra" in problems
    assert any("not one of the choices" in p for p in problems) and any(
        "confidence" in p for p in problems
    )
    assert schema_problems([], schema) == ["not an object"]
