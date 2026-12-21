# CRISGI

Welcome to the official documentation of Charting CRItical tranSient Gene Interactions (**CRISGI**) in disease progression across bulk, single-cell, and spatial transcriptomics!

## 🗺️ Overview

![Figure1](./figure/Figure1.png)

Critical transitions (CTs) in gene regulatory networks (GRNs) presage abrupt disease shifts, yet existing tools rank signals unsupervised at gene/module level, use unweighted enrichments, and underuse multimodal data. We present CRISGI, which models interaction-level critical transition dynamics across bulk, single-cell, and spatial transcriptomics, providing phenotype- and observation-level critical transition-score rank enrichment and critical transition presence/onset prediction. CRISGI outperforms existing methods on in silico benchmarks, prioritizes 128 symptom-onset-predictive interactions in H3N2 influenza with eight external validation datasets, uncovers stage-specific survival-linked interactions across TCGA cohorts, highlights CDK–FOXO interactions in colorectal cancer cells, and links LUM-centric interactions to invasive breast-tumor regions, yielding testable mechanistic hypotheses.

## 🚀 Getting Started

Want to start using it immediately? Check out the following sections:

### 📥 Installation

CRISGI is a Python package that can be installed via pip. You can install it from PyPI or from the source.

Details on how to install CRISGI can be found in the [Installation](installation.md) section.

### 🔧 Usage

CRISGI is designed to be user-friendly and easy to use. The package provides a set of functions that can be used to perform various tasks related to critical transitions in gene interactions.

### 📖 Tutorials

Moreover, you can find some tutorials in the [Tutorial](tutorial.md) section. These tutorials will guide you through the process of using CRISGI for your own data analysis.

## 📚 API Reference

For more detailed information, please refer to the [API Reference](api_reference.md).

## 📑 Citation

If you use CRISGI in your research, please cite the following [paper](https://doi.org/10.1186/s13059-026-04265-x):

APA format:

```
Lyu, C., Jiang, A., Ng, K. H., Liu, X., Liu, X., & Chen, L. (2026). Charting critical transient gene interactions in disease progression across bulk, single-cell, and spatial transcriptomics. Genome Biol 27, 390. https://doi.org/10.1186/s13059-026-04265-x
```


BibTeX format:

```bibtex
@article{crisgi,
  title={Charting critical transient gene interactions in disease progression across bulk, single-cell, and spatial transcriptomics},
  author={Lyu, Chengshang and Jiang, Anna and Ng, Ka Ho and Liu, Xiaoyu and Liu, Xiaoping and Chen, Lingxi},
  journal={Genome Biology},
  volume={27},
  number={1},
  pages={390},
  year={2026},
  doi={10.1186/s13059-026-04265-x},
  url={https://doi.org/10.1186/s13059-026-04265-x}
}
```

<div style="display:none;">
<script type='text/javascript' id='clustrmaps' src='//cdn.clustrmaps.com/map_v2.js?cl=ffffff&w=a&t=n&d=aehrmM5iUrNweGVMgYWen6iLrg21PDipO7L_XllJ1lo&co=2d78ad&cmo=3acc3a&cmn=ff5353&ct=ffffff'></script>
<script defer src='https://static.cloudflareinsights.com/beacon.min.js' data-cf-beacon='{"token": "aec36b862a47431a979dc263a1f98d74"}'></script>
</div>
