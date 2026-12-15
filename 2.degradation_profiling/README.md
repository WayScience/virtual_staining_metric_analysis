# Profiling simulated image degradation

How distorted does feature space become if the entire image dataset is subjected to simulated degradation, one kind at a time?

## Goals

Operating on the degraded image datasets generated from `1.image_degradation_simulation`, this analysis will select a subset of degradation datasets, jointly profile the reference and the degraded subset and quantify feature space distortion.

## Running

```bash
python -m pip install -e '.[profiling]'
python -m utils.profiling run --dry-run
python -m utils.profiling run --output-root results/joint --workers 4 --device cuda:0
```


### Profile targets

- **CP:** ten independent compartment × channel profiles: `nuclei/<channel>` and `cells/<channel>`.
	- Rows are single nuclei/single cell masks from segmetnation.
- **MorphEm:** one `joint` plus five independent channel prifles.
	- Rows contain MorphEm embeddings of nucleus-centered intensity crops.
	  Segmentation masks determine object eligibility and crop placement.
