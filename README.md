# Neural Audio Codecs for Passive Acoustic Monitoring

Code for the manuscript:

**"AI compression of natural soundscapes while preserving species detectability"**

Authors: Seraphina Korompis, Sarab Sethi, Sam Orchard

Imperial College London

Code archive: ...


## Overview

This repository contains the pipeline for evaluating neural audio codecs (EnCodec and DAC)
alongside conventional codecs (MP3 and Opus) for passive acoustic monitoring (PAM) data.
The pipeline assesses:

- **Reconstruction quality** (SI-SNR and STFT distance) relative to published performances
- **Downstream species detection performance** using pre-trained BirdNET and transfer-learned classifiers
- **Computational efficiency** (real-time factors on GPU and CPU)

Three bioacoustic datasets are evaluated:
- **AnuraSet:** tropical anurans, Brazil
- **Northeastern Birds:**  temperate birds, Ithaca NY, USA
- **Lemur:**  tropical rainforest, Madagascar


## Repository Structure
```
├── src/                                  # Core reusable library modules
│   ├── compress.py                       # Codec compression pipeline
│   ├── evaluate.py                       # Reconstruction quality metrics
│   ├── codec_embeddings.py               # Saves discrete codec tokens (DAC, EnCodec)
│   ├── birdnet_eval.py                   # Pre-trained BirdNET evaluation
│   ├── figures.py                        # Figure generation utilities
│   ├── config.py                         # Loads config.yaml (or the file in PAM_CONFIG)
│   └── utils.py                          # Shared utilities
│
├── scripts/
│   ├── reconstruction/                   # Stage 1: reconstruction and quality metrics
│   │   ├── run_benchmark.py              # Run compression and evaluation for all datasets: Northeastern Birds, Lemur, AnuraSet (raw)
│   │   ├── compress_anuraset_preprocessed.py  # Compression without evaluation, to obtain
│   │   │                                 #   compressed AnuraSet (pre-processed) data for transfer-learned classifiers
│   │   ├── merge_metrics.py              # Merge per-run metric files
│   │   ├── compute_recon_metrics_agg.py  # Aggregate reconstruction metrics (SI-SNR, STFT)
│   │   ├── compute_recon_metrics_rtf_agg.py  # Aggregate RTF metrics
│   │   ├── jobs/                         # PBS job and submit scripts
│   │   └── figures/                      # Reconstruction quality figures
│   │
│   └── downstream/                       # Downstream classification evaluation
│       ├── pretrained/birdnet/           # Stage 4: pre-trained BirdNET
│       │   ├── run_birdnet_detection.py  # Detection on original and reconstructed audio
│       │   ├── evaluate_birdnet.py       # Metrics from detections
│       │   └── jobs/                     # Run and submit scripts
│       ├── transfer_learned/             # Stages 2, 3 and 5: transfer-learned classifiers
│       │   ├── extract_birdnet_embeddings.py  # Embedding extraction
│       │   ├── embeddings/               # Per-dataset extraction wrappers
│       │   ├── create_temporal_split.py  # Temporal train/test splits
│       │   ├── train_classifier.py       # Train classifiers
│       │   ├── evaluate_classifier.py    # Evaluate classifiers
│       │   ├── merge_northeastern.py     # Merge Northeastern results
│       │   ├── run_transfer_learned.sh   # Train and evaluate for one dataset
│       │   └── jobs/                     # Embedding extraction job scripts
│       ├── analysis/                     # Numbers quoted in the paper text
│       │   ├── birdnet_text_numbers.py
│       │   └── confidence_shift_numbers.py
│       └── figures/                      # Stage 6: downstream performance figures
│           ├── additional/               # Figures not in the paper
│           └── jobs/                     # Job script for running a figure on HPC
│
├── config.yaml.example                   # Example configuration file
├── requirements-codec.txt                # Codec environment (top-level packages)
├── requirements-codec-lock.txt           # Codec environment (pinned versions)
├── requirements-birdnet.txt              # BirdNET environment (top-level packages)
├── requirements-birdnet-lock.txt         # BirdNET environment (pinned versions)
├── LICENSE
└── README.md
```

## Installation

This project was developed and run on the Imperial College London CX3 HPC cluster.

### 1. Clone the repository

```bash
git clone https://github.com/SeraKorompis/neural-codecs-for-pam.git
cd neural-codecs-for-pam
```

### 2. Create conda environments

Two environments are used:

| Environment | Python | Used for |
|---|---|---|
| `conda-codec-env` | 3.13 | Compression, reconstruction metrics, transfer-learned classifiers, figures |
| `conda-birdnet-env` | 3.11 | BirdNET embedding extraction, pre-trained BirdNET detection and evaluation |

The job scripts activate these names by default. If you use other names, set
`CONDA_ENV=<name>` when running the BirdNET scripts.

#### Codec environment

ffmpeg and libopus are not pip packages, so install them with conda first:

```bash
conda create -y -n conda-codec-env python=3.13
conda activate conda-codec-env
conda install -y -c conda-forge "ffmpeg=8.0.0=gpl*" libopus=1.6.1
pip install -r requirements-codec.txt
```

#### BirdNET environment

```bash
conda create -y -n conda-birdnet-env python=3.11
conda activate conda-birdnet-env
pip install -r requirements-birdnet.txt
```

#### Exact environments (optional)

`requirements-codec.txt` and `requirements-birdnet.txt` list the packages the code
imports, at the versions used in this study. For the full set of packages (including
dependencies) as frozen from the working environments, install from the lock files
instead:

```bash
pip install -r requirements-codec-lock.txt
pip install -r requirements-birdnet-lock.txt
```

The lock files were frozen on Linux with an NVIDIA GPU stack (CUDA 13), so they only
install on a similar system. On other systems use the two requirements files above.

### 3. Configure paths

```bash
cp config.yaml.example config.yaml
```

Edit `config.yaml` to point to your data directories:

```yaml
paths:
  source_dir:   /path/to/source_audio
  results_dir:  /path/to/results
  recon_dir:    /path/to/reconstructed_audio
  figures_dir:  /path/to/figures
```

---

## Datasets

The datasets are not included in this repository. Download them from the sources below
(each keeps its own licence) and cite the original authors if you use them.

| Dataset | Source | Cite | Licence |
|---------|--------|------|---------|
| AnuraSet | [Zenodo](https://zenodo.org/records/8342596) | Cañas et al. (2023) | [CC BY 1.0](https://creativecommons.org/licenses/by/1.0/) |
| Northeastern Birds | [Zenodo](https://zenodo.org/records/7079380) | Kahl et al. (2022) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Lemur | [Zenodo](https://zenodo.org/records/6331594) | Batist et al. (2022) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |

**References**

- Cañas, J. S. et al. (2023). AnuraSet: A dataset for benchmarking Neotropical anuran calls
  identification in passive acoustic monitoring. [Dataset]. Zenodo. 
  https://doi.org/10.5281/zenodo.8342596
- Kahl, S., Charif, R., Klinck, H. (2022). A collection of fully-annotated soundscape
  recordings from the Northeastern United States (Version 2) [Dataset]. Zenodo.
  https://doi.org/10.5281/zenodo.7079380
- Batist, C. H., Randriamanantena, F., Razafindraibe, M. N., Baden, A., Dufourq, E. (2022).
  Black-and-white ruffed lemur (*Varecia variegata*) calls for passive acoustic monitoring [Dataset]. Zenodo.
  https://doi.org/10.5281/zenodo.6331594

Once downloaded, datasets should be organised as follows:

```
source_dir/
├── anuraset/
│   ├── raw/
│   │   ├── raw_data/
│   │   └── strong_labels/
│   └── preprocessed/
│       └── metadata.csv
├── northeastern_us_soundscapes/
│   ├── soundscape_data/
│   ├── annotations.csv
│   └── species.csv
└── black_and_white_ruffed_lemur/
    ├── Audio1/
    └── Annotations1/
    ├── Audio3/
    └── Annotations3/
```

---

## Usage

The pipeline has six stages. Each stage reads the output of the earlier ones it needs.

| Stage | What it does | Needs | Environment |
|---|---|---|---|
| 1. Reconstruct | Compress and reconstruct audio, compute reconstruction metrics | none | codec |
| 2. Embeddings | Extract BirdNET embeddings | 1 | BirdNET |
| 3. Splits | Create temporal train/test splits (Northeastern, Lemur) | 2 | BirdNET |
| 4. Pre-trained BirdNET | Detect species with pre-trained BirdNET and evaluate | 1, 2, 3 (for Northeastern only) | BirdNET |
| 5. Transfer-learned | Train and evaluate classifiers on the embeddings | 1, 2, 3 | codec |
| 6. Figures | Make the paper figures | 4, 5 | codec |

All paths come from `config.yaml`. Scripts run with plain `bash` or `python`. On a PBS
cluster the same scripts can be submitted with `qsub`. The job scripts assume
`$HOME/miniforge3`, so edit them for other clusters.

### 1. Compress audio and evaluate reconstruction quality

```bash
python scripts/reconstruction/run_benchmark.py \
    --dataset anuraset --codec encodec --bitrates 24.0 --device cuda --mode full
```

Run once per dataset, codec and bitrate. Datasets: `anuraset`, `northeastern_birds`,
`lemur_s4a`, `lemur_swift1`, `lemur_swift2`. Codecs and bitrates: `encodec` (1.5, 3.0,
6.0, 12.0, 24.0), `dac` (2, 3, 6, 9), `mp3` (8, 16, 24), `opus` (8, 14, 24). Use
`--device cpu` for MP3 and Opus. `--mode test` uses a 3-file subset (see
[Testing without touching real results](#testing-without-touching-real-results)).

On a PBS cluster, `bash scripts/reconstruction/jobs/submit_benchmarks.sh` submits all 75
combinations (`DRY_RUN=1` prints the commands). It assumes an L40S GPU.

Then merge, aggregate and plot:

```bash
python scripts/reconstruction/merge_metrics.py --mode full
python scripts/reconstruction/compute_recon_metrics_agg.py
python scripts/reconstruction/compute_recon_metrics_rtf_agg.py
python scripts/reconstruction/figures/plot_metrics_vs_bitrate.py
```

### 2. Extract BirdNET embeddings

```bash
python scripts/downstream/transfer_learned/extract_birdnet_embeddings.py \
    --dataset northeastern
```

Run once per dataset (`anuraset`, `lemur`, `northeastern`). Embeddings are written to
`results/downstream/transfer_learned/embeddings/<dataset>/`.

### 3. Create temporal splits (Northeastern and Lemur)

```bash
python scripts/downstream/transfer_learned/create_temporal_split.py  # TODO: check arguments
```

AnuraSet uses its own split and needs no separate step.

### 4. Pre-trained BirdNET evaluation

Detection must finish before evaluation starts. The scripts activate `conda-birdnet-env`
from `$HOME/miniforge3`; set `CONDA_ENV=<name>` to use a different environment.

**Without a scheduler**, run the job scripts directly from the repository root:

```bash
bash scripts/downstream/pretrained/birdnet/jobs/run_birdnet_detection.sh
bash scripts/downstream/pretrained/birdnet/jobs/run_birdnet_evaluation.sh
```

A full run takes a long time on one machine. To run a single condition:

```bash
CODECS=mp3 BITRATES=8 bash scripts/downstream/pretrained/birdnet/jobs/run_birdnet_detection.sh
CODECS="original mp3" BITRATES=8 bash scripts/downstream/pretrained/birdnet/jobs/run_birdnet_evaluation.sh
```

Do not run detection jobs at the same time, because they write to the same file.

**On a PBS cluster** (run from the repository root):

```bash
bash scripts/downstream/pretrained/birdnet/jobs/submit_birdnet_detection.sh
```

This submits 16 chained jobs (the original audio, then each codec and bitrate). Each job
starts only after the previous one succeeds, because they append to the same file. If the
chain fails, submit it again and it resumes where it stopped. When the last job has
finished (`qstat`), submit evaluation:

```bash
bash scripts/downstream/pretrained/birdnet/jobs/submit_birdnet_evaluation.sh
```

To limit a run, set `CODECS` (space-separated), for example
`CODECS="mp3 opus" bash .../submit_birdnet_detection.sh`. The evaluation script also
accepts `BITRATES=8`. `DRY_RUN=1` prints the `qsub` commands without submitting.

Detections are written to `results/downstream/pretrained/birdnet/raw/` and the metrics
(`macro_metrics.csv`, `per_species.csv`) to `results/downstream/pretrained/birdnet/`.

### 5. Transfer-learned classifiers

```bash
bash scripts/downstream/transfer_learned/run_transfer_learned.sh <anuraset|lemur|northeastern>
```

For every condition this trains and evaluates the classifier under two scenarios:

- `on_original`: trained on original audio, tested on compressed audio.
- `on_compressed`: trained and tested on the same compressed audio.

The script refuses to run if results for that dataset already exist, so it never
overwrites or duplicates them. Northeastern takes the longest, so submit it as a job.

To run a single condition, call the underlying scripts directly:

```bash
python scripts/downstream/transfer_learned/train_classifier.py \
    --dataset anuraset --train_source encodec --train_bitrate 24.0
python scripts/downstream/transfer_learned/evaluate_classifier.py \
    --dataset anuraset --source encodec --bitrate 24.0 \
    --train_source encodec --train_bitrate 24.0
```

Results are written to `results/downstream/transfer_learned/{on_original,on_compressed}/<dataset>/`
as `macro_metrics.csv`, `per_species.csv` (not for Lemur, which has one class), `raw/`
(per-window scores) and `classifiers/`.

### 6. Generate paper figures

```bash
bash make_paper_figures.sh
```

## Testing without touching real results

Copy `config.yaml` to `config.test.yaml` and point `results_dir`, `recon_dir` and
`figures_dir` at an empty scratch folder. Keep `source_dir` as it is, since the scripts
only read it. Then set `PAM_CONFIG=config.test.yaml` when running a stage. The QUICK=1 mode (Stage 4 and 5) runs below refuse to start without it. Stage 1 does not, so always set PAM_CONFIG there, or --mode test will write into your real recon_dir.

**Stage 1 (reconstruction):** `--mode test` uses 3 files.

```bash
PAM_CONFIG=config.test.yaml python scripts/reconstruction/run_benchmark.py \
    --dataset northeastern_birds --codec mp3 --bitrates 8 --device cpu --mode test
```

**Stage 4 (pre-trained BirdNET):** run stage 1 above first. `QUICK=1` then runs the
original audio and MP3 at 8 kbps (detection on 3 files). Submit evaluation after
detection has finished.

With PBS cluster:

```bash
QUICK=1 PAM_CONFIG=config.test.yaml bash scripts/downstream/pretrained/birdnet/jobs/submit_birdnet_detection.sh
QUICK=1 PAM_CONFIG=config.test.yaml bash scripts/downstream/pretrained/birdnet/jobs/submit_birdnet_evaluation.sh
```

Without a scheduler, run the job scripts directly with the same settings:

```bash
export PAM_CONFIG=config.test.yaml
CODECS=mp3 BITRATES=8 N_FILES=3 bash scripts/downstream/pretrained/birdnet/jobs/run_birdnet_detection.sh
CODECS="original mp3" BITRATES=8 bash scripts/downstream/pretrained/birdnet/jobs/run_birdnet_evaluation.sh
```

`N_FILES` limits detection to the first 3 files and refuses to run without `PAM_CONFIG`.

**Stage 5 (transfer-learned):** `QUICK=1` runs two conditions (EnCodec 6.0 and DAC 9).
Link the real embeddings folder into the scratch folder first, because this stage reads
embeddings from `results_dir`. Do not run embedding extraction or
`create_temporal_split.py` through that link, since they write into it.

```bash
QUICK=1 PAM_CONFIG=config.test.yaml bash scripts/downstream/transfer_learned/run_transfer_learned.sh lemur
```

## Contact

For questions or problems with the code, please open an
[issue](https://github.com/SeraKorompis/neural-codecs-for-pam/issues) on this repository.
