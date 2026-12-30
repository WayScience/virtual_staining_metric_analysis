#!/usr/bin/env python
# coding: utf-8

# # Does higher image loss predict lower well retrieval AP at fixed blur?
# Use 4.3’s CP and MorphEm profiles and sample of up to 500 nuclei per cell line.
# For each query, rank all other wells on its plate and compute average precision (AP) for cell line, seeding density and their combination, excluding queries without positives for that target.
# Match 4.2’s Gaussian blur IQA by source fingerprint, FOV and nucleus ID.
# Negate SSIM, PSNR, their foreground versions and spectral PCC so larger values always mean greater loss.
# Average channels for complete nuclei, then nuclei within FOVs and FOVs equally within each query well.
# Keep losses in their original units after sign alignment because positive linear rescaling does not change ranks.

# In[1]:


import sys
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.metric_retrieval import metric_retrieval
from utils.analysis.retrieval import plot_retrieval

results = project / '4.degradation_analysis/results/4.5.metric_retrieval'
results.mkdir(parents=True, exist_ok=True)
queries, scores = metric_retrieval(per_line=500, bins=10)
queries.to_parquet(results / 'query_ap_and_losses.parquet', index=False)
scores.to_parquet(results / 'correlations.parquet', index=False)
blurred = scores.loc[scores.query_sigma > 0].copy()
display(blurred.groupby(['backend', 'target'])[['eligible', 'paired']].agg(['min', 'max']))


# ## Associations across query wells
# For each backend, target and directed query–gallery pair, correlate query loss with AP across eligible wells using Spearman ρ and Pearson r on ten percentile bins of average ranks.
# Negative values mean higher loss accompanies worse retrieval.
# Reference galleries are included; reference queries have no measured IQA loss and appear grey, as do constant inputs and fewer than three pairs.
# Summarize by the median across same-level or different-level pairs, not by pooling wells across blur levels.
# These are descriptive associations: wells recur across conditions and biology can affect both loss and retrieval.

# In[2]:


blurred['comparison'] = blurred.query_sigma.eq(blurred.gallery_sigma).map({True: 'Same', False: 'Different'})
methods = {'spearman': 'Spearman ρ', 'binned': '10% binned r'}
for method, label in methods.items():
    print(label)
    summary = blurred.pivot_table(index='metric_name', columns=['target', 'backend', 'comparison'],
                                  values=method, aggfunc='median')
    display(summary.round(3))
    for name, table in scores.groupby('metric_name'):
        fig = plot_retrieval(table, value_col=method, label=f'{label} · loss vs AP')
        fig.suptitle(name.replace('_', ' ').upper())
        fig.savefig(results / f'{name}_{method}.png', dpi=200)
        plt.close(fig)


# In[3]:


# Select any exported metric to compare both association measures.
metric = 'ssim'
for method in methods:
    display(Image(filename=str(results / f'{metric}_{method}.png'), width=1250))
