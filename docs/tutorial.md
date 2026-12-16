# 📖 Tutorial

There is a tutorial available in this section.

## [1. Bulk RNA-seq Example (Influenza A Bulk RNA-seq Data)](tutorial/gse30550.ipynb)

This [tutorial](tutorial/gse30550.ipynb) demonstrates how to use CRISGI with a bulk RNA-seq dataset of influenza A. The original dataset is available in the [GEO database](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE30550), and the raw & preprocessed data can be fetched from [zenodo](https://doi.org/10.5281/zenodo.16539389).

> **Version Compatibility Note:** By default, `calculate_entropy(..., symmetric=True)` computes local node Shannon entropy across the full symmetric 1st-order neighborhood `N_1(mu)` of the undirected background network. Both the cached outputs in `gse30550.ipynb` and the pre-trained model weights under `data/model/` are generated with this default `symmetric=True` setting. Pass `symmetric=False` to `calculate_entropy(...)` if you need to reproduce legacy upper-triangular outputs.