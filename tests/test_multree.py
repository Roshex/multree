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


def _canon(tree):
    def rec(n):
        return n.name if n.is_leaf() else "(" + ",".join(sorted(rec(c) for c in n.children)) + ")"
    return rec(tree)


def test_autopolyploidy_multree_enewick_and_nested_roundtrip():
    """Autopolyploidy (single-leaf, clade, mixed auto+allo, and nested auto+allo)
    round-trips losslessly through multree_to_dag, dag_to_multree, to_enewick, and enewick_to_dag."""
    cases = [
        # (mul_newick, expected_auto, expected_allo, expected_leaf_counts)
        ("(((A,A),B),C);", 1, 0, {"A": 2, "B": 1, "C": 1}),
        ("((((A,B),(A,B)),C),D);", 1, 0, {"A": 2, "B": 2, "C": 1, "D": 1}),
        ("(((A,A),B),(C,A));", 1, 1, {"A": 3, "B": 1, "C": 1}),
        ("(((A,A),B),(C,(A,A)));", 1, 1, {"A": 4, "B": 1, "C": 1}),
        ("((((A,B),(A,B)),C),(D,((A,B),(A,B))));", 1, 1, {"A": 4, "B": 4, "C": 1, "D": 1}),
    ]
    for nwk, exp_auto, exp_allo, exp_counts in cases:
        rt = ReticulateTree(nwk, is_multree=True)
        assert rt.get_auto_event_count() == exp_auto, nwk
        assert rt.get_allo_event_count() == exp_allo, nwk
        assert rt.get_reticulation_count() == exp_auto + exp_allo, nwk
        assert rt.get_leaf_counts() == exp_counts, nwk

        # DAG -> MUL-tree round-trip preserves exact topology
        unfolded = ReticulateTree.dag_to_multree(rt.dag)
        assert _canon(unfolded) == _canon(rt.tree), nwk

        # mu root copy-number vector matches true ploidy counts
        taxa, vec = rt.get_mu_root_vector()
        assert dict(zip(taxa, vec)) == exp_counts, nwk

        # eNewick round-trip preserves topology, auto/allo event counts, and leaf counts
        en = rt.to_enewick()
        assert "#H" in en, (nwk, en)
        rt2 = ReticulateTree(en)
        assert _canon(rt2.tree) == _canon(rt.tree), (nwk, en)
        assert rt2.get_leaf_counts() == exp_counts, (nwk, en)
        assert rt2.get_auto_event_count() == exp_auto, (nwk, en)
        assert rt2.get_allo_event_count() == exp_allo, (nwk, en)
        assert rt2.get_reticulation_count() == exp_auto + exp_allo, (nwk, en)

    # Direct eNewick inputs (including parallel-edge autopolyploidy)
    rt_auto_en = ReticulateTree("((((A)#H1,#H1),B),C);")
    assert rt_auto_en.get_auto_event_count() == 1
    assert rt_auto_en.get_allo_event_count() == 0
    assert rt_auto_en.get_leaf_counts() == {"A": 2, "B": 1, "C": 1}

    rt_clade_auto_en = ReticulateTree("((((A,B)#H1,#H1),C),D);")
    assert rt_clade_auto_en.get_auto_event_count() == 1
    assert rt_clade_auto_en.get_allo_event_count() == 0
    assert rt_clade_auto_en.get_leaf_counts() == {"A": 2, "B": 2, "C": 1, "D": 1}

    # Edit distance must distinguish an autopolyploid network from the plain species tree
    assert rt_auto_en.get_edit_distance(ReticulateTree("((A,B),C);")) > 0.0

    # Malformed eNewick raises ValueError (undefined ref, cycle, duplicate def)
    for bad in ("((A,B),(C,#H9));", "((#H1,A)#H1,B);", "(((A)#H1,B),((C)#H1,#H1));"):
        with pytest.raises(ValueError):
            ReticulateTree(bad)


def test_compare_ploidy_diff_missing_taxa_and_heatmap_and_are_identical(tmp_path):
    """Missing taxa must never produce negative TP/intersect in compare_ploidy_diff;
    are_identical agrees without NP-hard GED; plot_comparison_heatmaps accepts str path and show=False."""
    res = cr.compare_ploidy_diff({"A": 2, "B": 1}, {"A": 2, "C": 3})
    assert res["TP"] >= 0 and res["FP"] >= 0 and res["FN"] >= 0
    assert 0.0 <= res["dist"] <= 1.0
    assert res["TP"] == 1 and res["FP"] == 2 and res["FN"] == 0

    a, b, c = ReticulateTree(GT, is_multree=True), ReticulateTree(SAME, is_multree=True), ReticulateTree(OTHER)
    assert cr.are_identical(a, b)
    assert not cr.are_identical(a, c)

    out = one_stop_compare({"t1": GT, "t2": SAME, "t3": OTHER}, printout=False)
    cr.plot_comparison_heatmaps(out["comparisons"], out["data"], save_path=str(tmp_path / "hm"), show=False)
    assert (tmp_path / "hm" / "num_rets_diff_heatmap.png").is_file()


def test_visualization_scaling_and_non_mutation(tmp_path):
    """Figure dimensions scale with graph size; visualize, visualize2, and interact all
    render cleanly without mutating DAG node attributes."""
    small = ReticulateTree("((((A)#H1,#H1),B),((C,#H1),D));")
    # Build a 24-taxon tree with 2 reticulations
    big_leaves = [f"Taxon_{i:02d}" for i in range(24)]
    def build_bal(lst):
        if len(lst) == 1:
            return lst[0]
        m = len(lst) // 2
        return f"({build_bal(lst[:m])},{build_bal(lst[m:])})"
    left = build_bal(big_leaves[:12])
    right = build_bal(big_leaves[12:])
    big_nwk = f"(({left},({big_leaves[0]},{big_leaves[1]})),({right},({big_leaves[12]},{big_leaves[12]})));"
    big = ReticulateTree(big_nwk, is_multree=True)

    _, _, small_sz, small_ns, _, _ = ReticulateTree._vis_layout_and_style(small.dag)
    _, _, big_sz, big_ns, _, _ = ReticulateTree._vis_layout_and_style(big.dag)
    assert big_sz[0] > small_sz[0] and big_sz[1] >= small_sz[1]
    assert big_ns <= small_ns

    p1, p2, p3 = tmp_path / "big_v1.png", tmp_path / "big_v2.png", tmp_path / "big_int.html"
    big.visualize(filename=str(p1), launch=False, title="24-taxon Network")
    big.visualize2(filename=str(p2), launch=False)
    big.interact(filename=str(p3), launch=False)
    assert p1.stat().st_size > 0 and p2.stat().st_size > 0 and p3.stat().st_size > 0
    # visualize2 must not pollute G.nodes with stray 'layer' attribute
    assert all("layer" not in data for _, data in big.dag.nodes(data=True))
