# Exploratory notebooks (non-authoritative)

These four files are raw Colab-notebook exports from early experimentation
(`Untitled9/10/11.ipynb`, `latest.ipynb`). They are kept for provenance only.

**They are not the source of any number in the paper and should not be run
as part of the reproducibility pipeline.** Each contains a different,
mutually-inconsistent, ad hoc implementation of the transfer mechanism
(different reference-layer selection, different gating heuristics, some
figure numbers hardcoded directly in plotting code rather than computed).

The single canonical implementation is `methods/clc/model.py::fit_clc_nmf`,
exercised end-to-end by `experiments/benchmark.py::run_benchmark`. All
numbers in the paper are generated from that path only.
