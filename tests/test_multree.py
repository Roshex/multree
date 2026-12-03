"""multree: reading MUL-trees and networks, and the comparison measures.

The pairwise checks are those of PhyloFold's tests/test_evaluate.py, here on the package itself.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")                                   # no windows from the plots

import pytest

from multree import compare_reticulations as cr
from multree.compare_reticulations import pairwise_compare, one_stop_compare
from multree.reticulate_tree import ReticulateTree

GT = "((A,B),(C,(A,D)));"                               # one reticulation: A beside D
SAME = "((C,(D,A)),(B,A));"                             # the same MUL-tree, reordered
OTHER = "((A,B),(C,D));"                                # no reticulation

try:
    import phylonetwork  # noqa: F401
    HAVE_MU = True
except ImportError:
    HAVE_MU = False


def test_reticulation_count():
    assert ReticulateTree(GT, is_multree=True).get_reticulation_count() == 1
    assert ReticulateTree(OTHER, is_multree=True).get_reticulation_count() == 0


@pytest.mark.filterwarnings("ignore:mu-distance not computed")
@pytest.mark.parametrize("partial", [False, True])
def test_pairwise_compare(partial):
    gt = ReticulateTree(GT, is_multree=True)
    same = pairwise_compare(gt, ReticulateTree(SAME, is_multree=True), partial_match=partial)
    other = pairwise_compare(gt, ReticulateTree(OTHER, is_multree=True), partial_match=partial)
    assert same["ret_leaf_jaccard"]["dist"] == 0.0 and same["ret_sisters_jaccard"]["dist"] == 0.0
    assert same["num_rets_diff"] == 0
    assert same["edit_distance"] == pytest.approx(0.0)
    assert other["ret_leaf_jaccard"]["dist"] == 1.0
    assert other["ploidy_diff"]["FN"] == 1
    assert other["num_rets_bias"] == -1
    assert other["edit_distance"] > 0
    if HAVE_MU:
        assert same["mu_distance"] == pytest.approx(0.0) and same["mu_scored"] == 1.0
    else:                                               # everything else still computed
        assert math.isnan(same["mu_distance"]) and same["mu_scored"] == 0.0


def test_matching_measures_directly():
    """The calls GRANDMA's experiment report makes."""
    a, b = ReticulateTree(GT, is_multree=True), ReticulateTree(SAME, is_multree=True)
    la, lb = a.get_reticulation_leaves(), b.get_reticulation_leaves()
    match = cr.run_hungarian_on_groups(la.values(), lb.values())
    assert cr.match_and_compare(la, lb, precomputed_match=match)["dist"] == 0
    assert cr.match_and_compare(la, lb, a.get_reticulation_sisters(), b.get_reticulation_sisters(), match)["dist"] == 0


@pytest.mark.skipif(not HAVE_MU, reason="mu-distance needs phylonetwork")
def test_mu_distance():
    a, b = ReticulateTree(GT, is_multree=True), ReticulateTree(SAME, is_multree=True)
    assert math.isclose(a.get_mu_distance(b, normalize=True), 0.0, abs_tol=1e-12)


@pytest.mark.filterwarnings("ignore:mu-distance not computed")
def test_edit_distance_switch_tables_and_plots(tmp_path):
    """The default includes the edit distance; the switch drops only it; identical networks have
    edit distance 0; the many-network tables and the plots run."""
    a = ReticulateTree(GT, is_multree=True)
    b = ReticulateTree(OTHER)
    full = pairwise_compare(a, b)
    fast = pairwise_compare(a, b, edit_distance=False)
    assert list(full)[0] == "edit_distance" and list(fast) == list(full)[1:], list(full)
    same = lambda x, y: (math.isnan(x) and math.isnan(y)) if isinstance(x, float) and x != x else x == y
    assert all(same(fast[k], full[k]) for k in fast)
    assert a - ReticulateTree(SAME) == 0.0
    r = one_stop_compare({"x": GT, "y": OTHER}, printout=False)
    assert r["comparisons"] is not None, r["logs"]
    assert set(r["comparisons"]) >= {"edit_distance", "num_rets_diff", "ret_leaf_jaccard"}
    v1, v2 = tmp_path / "v1.png", tmp_path / "v2.png"
    a.visualize(filename=str(v1), launch=False)
    a.visualize2(filename=str(v2), launch=False)
    assert os.path.getsize(v1) > 0 and os.path.getsize(v2) > 0
