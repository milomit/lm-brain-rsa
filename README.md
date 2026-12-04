# Model–brain RSA: causal versus bidirectional language models

Code for the Workgroup 3 lab report *Do causal and bidirectional language models
track the brain differently?* We correlate representational dissimilarity
matrices (RDMs) from every layer of BERT and GPT-2 with fMRI RDMs from the left
anterior temporal lobe (LATL) and an early visual control region, across all
eight participants of the Wehbe et al. (2014) dataset.

## Data

Download the eight participants of the *Harry Potter* fMRI dataset into `data/`:

```bash
mkdir -p data
for i in 1 2 3 4 5 6 7 8; do
  curl -L -o data/subject_$i.mat http://www.cs.cmu.edu/~fmri/plosone/files/subject_$i.mat
done
curl -L -o data/tr_texts.txt \
  https://raw.githubusercontent.com/clclab/ANCM/main/lab2/tr_texts.txt
```

`tr_texts.txt` holds the chapter as presented, one line per scanner volume (TR),
and comes with the course tutorial.

## Models

Weights are read from `models/<model-name>/` if present, otherwise from the
Hugging Face hub. To pin them locally:

```bash
mkdir -p models/bert-base-uncased models/gpt2
for f in config.json tokenizer_config.json vocab.txt tokenizer.json model.safetensors; do
  curl -L -o models/bert-base-uncased/$f https://huggingface.co/bert-base-uncased/resolve/main/$f
done
for f in config.json tokenizer_config.json vocab.json merges.txt tokenizer.json model.safetensors; do
  curl -L -o models/gpt2/$f https://huggingface.co/gpt2/resolve/main/$f
done
```

## Setup

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Running

```bash
cd src
python run_analysis.py        # writes results/rsa_scores.json
python stats_and_figures.py   # writes results/stats.json and figures/

# sensitivity check: same pipeline without unit standardisation
python run_analysis.py --no-standardise --outdir ../results/raw
python stats_and_figures.py --results ../results/raw/rsa_scores.json \
    --out ../results/raw/stats.json --figdir ../results/raw
```

Preprocessed scans are cached in `cache/`, so reruns skip nilearn cleaning.

Model activations are standardised per unit within each layer for both models, and GPT-2
runs keep leading spaces and get a leading end-of-text token, so the position-0 attention
sink lands on a dummy position rather than on the first word of a passage.
A full run takes roughly 20 minutes on a laptop CPU.

## Files

| File | Purpose |
|---|---|
| `src/brain_rsa.py` | Subject loading, preprocessing, ROIs, RDMs, RSA, permutation nulls |
| `src/model_activations.py` | Per-layer, per-word activations for BERT and GPT-2 |
| `src/run_analysis.py` | Group-level loop over participants and regions |
| `src/stats_and_figures.py` | Noise ceiling, circular-shift nulls, voxel-count control, report figures |

## References

Wehbe, L., Murphy, B., Talukdar, P., Fyshe, A., Ramdas, A., & Mitchell, T. (2014).
Simultaneously uncovering the patterns of brain regions involved in different
story reading subprocesses. *PLOS ONE, 9*(11), e112575.
