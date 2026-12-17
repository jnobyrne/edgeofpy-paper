# Code for the edgeofpy paper

Analysis and figure code for O'Byrne J & Jerbi K, *edgeofpy: a Python
toolbox for measuring the distance to criticality in brain dynamics*.
All results were computed with [edgeofpy](https://github.com/jnobyrne/edgeofpy)
1.0.0 (PyPI).

| Folder / file | Content |
|---|---|
| `figures/` | One script per figure (Figs 1-9), writing into `output/` |
| `analysis/spikes/` | Neuropixels spiking data (Fig 8) |
| `analysis/propofol/` | Propofol sedation EEG (Fig 9) |
| `analysis/criticality.py`, `analysis/avalanche_extras.py` | Shared EEG measures |
| `results/` | The analysis outputs that the figures read |
| `config.py` | Data and output paths |
| `run_all.sh` | Reruns every analysis from the raw data |
| `make_figures.sh` | Draws all figures from `results/` |

## Setup

Python 3.10 or later.

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt

Figs 2-7 are drawn from the gallery examples of the edgeofpy documentation,
which are in the source tree but not in the PyPI package. Clone edgeofpy at
the release used here, next to this folder (or anywhere, and set
`EDGEOFPY_SRC` to its path):

    git clone --branch v1.0.0 https://github.com/jnobyrne/edgeofpy.git ../edgeofpy

## Figures

The results needed for the figures are included, so the figures can be
drawn without the raw data:

    ./make_figures.sh

| Figure | Script | Reads |
|---|---|---|
| Fig 1 | `fig1_overview.py` | (schematic) |
| Figs 2-7 | `fig2_avalanches.py` ... `fig7_dcc_reliability.py` | edgeofpy gallery examples (simulations, fixed seeds) |
| Fig 8 | `fig8_spikes.py` | `results/spikes/` |
| Fig 9 | `fig9_propofol.py` | `results/propofol/` |

## Data

To rerun the analyses, download the two datasets and set their locations
(default: `data/chennu` and `data/stringer2019` in this folder).

| Dataset | Used for | Source and licence | Expected layout (environment variable) |
|---|---|---|---|
| Neuropixels spontaneous spiking, 3 mice x 8 probes (Stringer, Pachitariu, Steinmetz et al. 2019) | Fig 8 | Janelia figshare, doi:10.25378/janelia.7739750, CC BY-NC 4.0 | `spks/spks{Krebs,Waksman,Robbins}_Feb18.mat` (`STRINGER_DIR`) |
| Propofol sedation EEG, 20 subjects x 4 levels (Chennu et al. 2016) | Fig 9 | University of Cambridge repository, doi:10.17863/CAM.68959, CC BY 2.0 UK | `Sedation-RestingState/*.set`, `*.fdt` and `datainfo.mat` (`CHENNU_DIR`) |

## Rerunning the analyses

    ./run_all.sh 6

This takes several hours with 6 workers and overwrites `results/`. The
per-recording EEG scripts skip recordings whose output already exists, so
an interrupted run can resume; `FRESH=1 ./run_all.sh 6` starts over. Only
the outputs that the figures read are included in `results/`; the run also
writes the per-recording intermediate files.

Settings, in brief (details in each script's docstring):

- Spikes: all units pooled; avalanches with the conventional definition
  (bin = mean inter-spike interval) and with the population count
  thresholded at its median (1-10 ms bins); covariance dispersion and
  lambda_max per probe; d2 of the population count (40-ms bins, AR order 10).
- Propofol EEG: data as distributed (91 channels, 250 Hz, 0.5-45 Hz).
  Fig 9A-D, H and L: one Gaussian event threshold for all 80 recordings
  (2.8 SD, `tol` = 2) and 16-ms bins (`avalanches_v2.py`,
  `sigma_chi_v2.py`). Fig 9E-G, I-K: `measures.py`. Statistics: linear
  mixed model of the z-scored measure on plasma propofol with a random
  intercept per subject; Wilcoxon signed-rank test of recovery against
  baseline (`stats.py`).

## Licence

Apache-2.0 (see `LICENSE`). The datasets have their own licences (above)
and are not included.
