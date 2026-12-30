#!/usr/bin/env python
# coding: utf-8

# # Which metrics track retrieval and distortion most consistently?
# Read 4.5’s saved well retrieval correlations and recompute 4.2’s distortion correlations from the matched Gaussian blur data.
# Each retrieval target contributes 42 directed blur pairs per backend (126 overall), excluding reference queries.
# FOV dots represent six blur levels; nucleus correlations span cell lines, blur levels and whole CP compartment–channel groups or MorphEm channels.
# Negative retrieval correlations mean greater loss accompanies lower AP; positive distortion correlations mean greater loss accompanies more profile change.

# In[1]:


import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.metric_retrieval import correlation_distributions, distortion_correlations

root = project / '4.degradation_analysis/results'
results = root / '4.6.correlation_summary'
results.mkdir(parents=True, exist_ok=True)
retrieval = pd.read_parquet(root / '4.5.metric_retrieval/correlations.parquet', filters=[('query_sigma', '>', 0)])
distortion = distortion_correlations(per_line=500, bins=10)


# ## Full and condensed distributions
# Both layouts order metrics by median absolute retrieval Spearman correlation across backends and targets.
# The condensed row compares joint cell line and density retrieval with FOV and nucleus distortion.
# Boxes span the middle 50%, black lines mark medians and whiskers extend to the last observations within 1.5 IQR.
# Grey indicates absolute correlation below 0.10, a descriptive threshold.
# Compare median absolute correlation for strength, signed IQR for spread and the fraction near zero for consistently weak associations.
# A small signed median can hide reversals across targets; these distributions are not confidence intervals.

# In[2]:


for method, label in [('spearman', 'Spearman ρ'), ('binned', '10% binned r')]:
    for condensed, suffix in [(False, ''), (True, '_condensed')]:
        fig, stats = correlation_distributions(retrieval, distortion, method, label, condensed=condensed)
        fig.savefig(results / f'distributions_{method}{suffix}.png', dpi=200)
        plt.show()
    stats.to_csv(results / f'distributions_{method}.csv')
    if method == 'spearman':
        display(stats.loc['All retrieval'].sort_values('median_abs', ascending=False).round(3))
