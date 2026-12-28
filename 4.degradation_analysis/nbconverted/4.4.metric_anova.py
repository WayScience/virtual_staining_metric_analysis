#!/usr/bin/env python
# coding: utf-8

# # How much metric variation is associated with degradation and biology?
# Use all sampled nuclei from `production_all` across 36 variants without profile filtering or channel averaging.
# Fit a Type II ANOVA for each metric and family with categorical cell line, seeding density and channel, continuous severity and all pairwise interactions.
# Severity uses the recorded displacement fraction, noise standard deviation fraction, blur σ in pixels, gamma or morphology iterations, not an ordinal rank.
# Exclude nonfinite values per metric.
# Count-weighted group means and within-group sums of squares reproduce the individual-observation fit.

# In[1]:


import sys
from pathlib import Path

from IPython.display import Image, display

project = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project_config.yaml').exists())
sys.path.insert(0, str(project))
from utils.analysis.anova import metric_anova

results = project / '4.degradation_analysis/results/4.4.metric_anova'
results.mkdir(parents=True, exist_ok=True)
anova = metric_anova()
counts = anova.pivot_table(index='metric_name', columns='transform_name', values='n_obs', aggfunc='first')
assert counts.shape == (8, 6) and counts.notna().all().all()
anova.to_parquet(results / 'variance_partition_results.parquet', index=False)
display(counts)


# ## Effect sizes by metric
# Each effect size is a term’s Type II sum of squares divided by the corrected total (η²).
# The design is unbalanced, so the stacks are not normalized to 100%.
# Nuclei share fields and wells and recur across channels and severity levels; interpret effects descriptively.
# Gamma 1 leaves the image unchanged, so infinite PSNR scores reduce the counts above.
#
# The bars show all 11 terms, with stripes for non-severity main effects and dots for interactions.
# The radars group those terms into severity, severity interactions, other main effects, other interactions and residual.
# Export both bar styles and all three radar layouts; preview one bar style and both radar orientations below.

# In[2]:


from utils.analysis.anova_plots import anova_plots

plots = anova_plots(anova, results / 'plots')
for name in ['anova_metric_color', 'anova_radar', 'anova_radar_by_degradation']:
    display(Image(filename=str(plots[name]), width=1050))
