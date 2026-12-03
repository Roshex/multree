# multree

Reticulate trees - multi-labelled trees (MUL-trees) and phylogenetic networks in extended Newick - and
measures to compare them: reticulation counts, ploidy differences, reticulation leaves and sisters
(Jaccard distances after Hungarian matching), the mu-distance, the graph edit distance, and pairwise
comparison tables and heatmaps.

Used by [GRANDMA](https://github.com/Roshex/Grandma), PhyloFold (`phylofold.evaluate`) and the benchmark of
polyploid network inference methods [polyploid-benchmark](https://github.com/tomulanovski/polyploid-benchmark/).
In GRANDMA this code was the `Reticulate_Tree` folder.

## Installation

Python 3.10 or newer:

```bash
pip install multree                                    # once released on PyPI
pip install "git+https://github.com/Roshex/multree.git"
```

The mu-distance needs `phylonetwork==2.2.2` (`pip install "multree[mu]"`). Its setup fails on
Python >= 3.12 (its `versioneer.py` uses `SafeConfigParser`): there, install it from the sdist with
that name changed to `ConfigParser`, or use Python 3.10/3.11. Without phylonetwork everything else
works; `pairwise_compare` then reports `mu_distance` as NaN and `mu_scored` as 0, with one warning.

## Use

```python
from multree.reticulate_tree import ReticulateTree
from multree.compare_reticulations import pairwise_compare

truth = ReticulateTree("((A,B),(C,(A,D)));", is_multree=True)
inferred = ReticulateTree("((A,B),(C,D));")
print(truth.get_reticulation_count(), truth.get_reticulation_leaves(), truth.get_reticulation_sisters())
print(pairwise_compare(truth, inferred))                  # every metric; edit_distance=False skips the slowest
print(truth - inferred)                                   # graph edit distance
```

More in [examples/multree_demo.ipynb](https://github.com/Roshex/multree/blob/HEAD/examples/multree_demo.ipynb).
Tests: `pip install -e ".[test]"`, then `pytest`.

## Contents

| file | contents |
| --- | --- |
| `reticulate_tree.py` | `ReticulateTree`: Newick / MUL-tree / extended Newick (#H) / ete3 / networkx input; MUL-tree -> network by HOLM folding (`multree_to_dag`) or Polyphest-style folding (`polyphest_multree_to_dag`); network -> MUL-tree; extended Newick out; reticulation count, leaves and sisters; edit distance (`get_edit_distance`, `a - b`, `get_edit_distance_multree`); mu-distance; plots |
| `compare_reticulations.py` | `pairwise_compare` and the many-network tables (`pairwise_comparison`, `one_stop_compare`), `are_identical`, heatmaps |
| `holm_python.py` | Ronen's earlier standalone HOLM implementation, superseded by `multree_to_dag`; kept for reference |
| `tests/test_multree.py` | the pairwise checks of PhyloFold's `test_evaluate.py` on the package: both Jaccard modes, mu-distance, `num_rets_bias`, the `edit_distance` switch, `one_stop_compare`, and `visualize` / `visualize2` with `launch=False` |

## Provenance

My original code with bug fixes and expansion by Tom Ulanovski in his benchmark copy `polyploid-benchmark`
is built and expanded, e.g. with the mu metric. This package is Tom's copy as the base,
with everything of my version that his copy had dropped restored, and one
bug fixed. It gives the same values as the copy that scored the benchmark tables (Polyphest,
GRAMPA-iter, AlloppNET, ...).

**Ronen** (original files): HOLM folding and the Polyphest-style folding,
`dag_to_multree`, extended Newick in/out, reticulation count / leaves /
sisters, leaf counts, the graph edit distance, `pairwise_compare` with
number of reticulations, ploidy difference (TP/FP/FN), reticulation
descendants and sisters Jaccard with Hungarian matching,
`pairwise_comparison`, `one_stop_compare`, `are_identical`, heatmaps,
`visualize`, `visualize2`, `interact`, `holm_python.py`.

**Tom** (benchmark additions):
- mu-distance: `get_mu_distance`, `get_mu_root_vector`, orchard certificate
  (`is_orchard`, `orchard_certificate`), `compare_mu` -> `mu_distance`, `mu_scored`;
- `partial_match` for the Jaccard metrics (best-match only, no penalty for
  unmatched reticulations); the benchmark uses it only for
  `SINGLE_RETICULATION_METHODS = {'grampa'}`;
- `_matched` Jaccard variants, `polyploid_species_jaccard`, `num_rets_bias`;
- semantics: an autopolyploid node counts as a reticulation, with
  `auto_events` / `allo_events` per node (`get_auto_event_count`,
  `get_allo_event_count`); `compare_num_rets` returns `{'signed', 'abs'}`;
- `refold=True` (unfold a network to its MUL-tree and fold again);
  `#` accepted in extended Newick labels; `get_edit_distance_multree`.

**Restored** (missing in Tom's copy):
- `visualize(filename=None, uid_labeled=False, launch=True)` (barycentric
  layout) and `visualize2(..., launch=True)`; `launch=False` writes the HTML
  without opening a browser (for clusters and tests);
- the edit distance in `pairwise_compare` (`edit_distance=True` by default;
  `edit_distance=False` skips it, as Tom's scripts did, because it can
  run for very long on large networks);
- the "Clustering A/B" example in `compare_reticulations.py`.

**Fixed:** `get_edit_distance(normalize=True, timeout=None)` took the
first value of `nx.optimize_graph_edit_distance`, which is only the first,
loose upper bound of an anytime search (identical networks written in a
different order scored 0.67). It now returns the exact minimum
(`nx.graph_edit_distance`), or the best value found within `timeout`
seconds. The GED inside the Polyphest-style folding is not checked yet.
`holm_python.py` imported a module by an old name; it now imports `ReticulateTree` from this
package. Its `__main__` demo still calls `get_number_of_special_nodes`, which does not exist.

**Changed as a package:** the modules import each other within the package (they also still work
as a plain folder on `sys.path`), and `compare_mu` treats a missing phylonetwork like a pair it
cannot score (NaN, `mu_scored` 0, one warning) instead of raising, since phylonetwork cannot be
pip-installed on Python >= 3.12.

## Dependencies

ete3 (Python >= 3.13 also needs `legacy-cgi`, installed automatically), networkx, scipy, numpy,
pandas, matplotlib, seaborn, pyvis; phylonetwork 2.2.2 for the mu-distance (see Installation).

## License

GNU General Public License v3 or later (see [LICENSE](https://github.com/Roshex/multree/blob/HEAD/LICENSE)).
