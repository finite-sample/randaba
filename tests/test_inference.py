import numpy as np
import pytest

from randaba import designs, inference


def test_contrast_matches_group_means_for_many_draws():
    rng = np.random.default_rng(0)
    y = rng.normal(size=30)
    z = np.array([designs.crd(30, 3, rng) for _ in range(5)])
    got = inference.contrast(y, z, 2, 0)
    want = [y[d == 2].mean() - y[d == 0].mean() for d in z]
    np.testing.assert_allclose(got, want)
    assert np.isclose(inference.contrast(y, z[0], 2, 0), want[0])


def test_ri_pvalue_counts_observed_and_ties():
    assert inference.ri_pvalue(1.0, np.array([0.5, -1.0, 2.0])) == 0.75
    assert inference.ri_pvalue(3.0, np.array([0.5, -1.0, 2.0])) == 0.25


def test_ri_test_has_size_under_sharp_null():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 3))
    y = x.sum(axis=1) + rng.normal(size=40)
    ref = np.array([designs.randomized_aba(x, 4, rng) for _ in range(199)])
    stats = inference.contrast(y, ref, 0, 1)
    pvals = [inference.ri_pvalue(s, np.delete(stats, i)) for i, s in enumerate(stats)]
    # Exchangeable draws: p-values are uniform on {1/199, ..., 1}.
    assert abs(np.mean(np.array(pvals) <= 0.05) - 0.05) < 0.02


@pytest.mark.parametrize(
    ("y", "z"),
    [
        ([1, 2], [0]),
        ([[1, 2]], [0, 1]),
        ([1, np.nan], [0, 1]),
        ([1, 2], [0, 0]),
        ([1, 2], [[0, 1], [1, 1]]),
        ([1, 2], 0),
    ],
)
def test_contrast_rejects_invalid_outcomes_or_assignments(y, z):
    with pytest.raises(ValueError, match=r"outcome|arms"):
        inference.contrast(y, z, 0, 1)


@pytest.mark.parametrize(
    ("observed", "reference"),
    [(np.nan, [1]), (np.inf, [1]), ([1], [1]), (1, []), (1, [[1, 2]]), (1, [np.nan])],
)
def test_ri_pvalue_rejects_invalid_statistics(observed, reference):
    with pytest.raises(ValueError, match=r"stat_obs|stat_ref"):
        inference.ri_pvalue(observed, reference)


def test_ri_pvalue_accepts_list_and_counts_near_ties():
    assert inference.ri_pvalue(1.0, [1 - 1e-12, -1.0, 0.0]) == 0.75


@pytest.mark.parametrize(
    ("offset", "scale"), [(0, 1e-14), (0, -1e-14), (2**52, 1), (0, 1)]
)
def test_exact_tail_is_invariant_to_units_and_origin(offset, scale):
    from itertools import combinations

    # Every four-person arm occurs once. Only the lowest and highest four tie.
    draws = np.array(
        [[int(i in group) for i in range(8)] for group in combinations(range(8), 4)]
    )
    y = offset + scale * np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])
    for order in (np.arange(8), np.array([6, 3, 7, 2, 4, 1, 0, 5])):
        stats = inference.contrast(y[order], draws[:, order], 1, 0)
        assert inference.ri_pvalue(stats[0], stats[1:]) == 2 / 70
        assert stats[0] / scale == pytest.approx(-4.25)


@pytest.mark.parametrize("unit", [1e-100, 1.0, 1e100])
def test_tolerance_is_relative_even_below_one(unit):
    reference = unit * np.array([1 - 1e-12, 0.9, 0, -1])
    assert inference.ri_pvalue(unit, reference) == 3 / 5
    assert inference.ri_pvalue(0, reference) == 1


def test_decimal_roundoff_does_not_break_zero_ties():
    from itertools import combinations

    draws = np.array(
        [[int(i in group) for i in range(8)] for group in combinations(range(8), 4)]
    )
    y = np.arange(8)
    # Both arms total 14 for each of these assignments.
    tied = np.flatnonzero(draws @ y == 14)
    for unit in (0.1, 1e-14, 1e12):
        stats = inference.contrast(y * unit, draws, 1, 0)
        for i in tied:
            assert inference.ri_pvalue(stats[i], np.delete(stats, i)) == 1


def test_one_extreme_reference_does_not_turn_small_values_into_ties():
    assert inference.ri_pvalue(1.0, [0.0, 0.1, 1e30]) == 0.5
