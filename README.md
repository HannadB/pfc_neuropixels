# pfc_neuropixels

Analysis code for:

> den Bakker, H. & Kloosterman, F. (2025) Neurons in the medial prefrontal cortex that are not modulated by hippocampal sharp-wave ripples show stronger spatial tuning and choice-related activity. eLife, doi: 10.7554/eLife.104254.

Simultaneous Neuropixels 1.0 recordings from rat medial prefrontal cortex (dorsal and ventral) and dorsal hippocampus (CA1) during a plus-maze rule-switching task.

## Data

| What | Where |
|---|---|
| Kilosort output and decoders per session | Harvard Dataverse: https://doi.org/10.7910/DVN/0IQ7GV |
| Intermediate results used to make the figures (`.csv`, `.pkl`) | `preprocessed/` in this repository |

## Installation

Open a terminal (Linux/macOS) or an Anaconda Prompt (Windows), go to the repository folder and run:

```
cd path/to/your/pfc_neuropixels
conda env create -f environment.yml
conda activate pfc_neuropixels
spyder
```

In Spyder, set the working directory to the repository folder (`Tools > Preferences > Current working directory`) or create a project (`Projects > New project`). Paths to `configs/`, `preprocessed/` and `fklab/` are relative to the root. 

The Kloosterman lab toolbox `fklab` (v1.11.0) is included in the `fklab/` folder, so it doesn't need to be installed separately (see `fklab/README.md`).

The figure scripts run with the files in `preprocessed/`, on any operating system. The preprocessing pipeline also needs the per-session data.

To use the per-session data, download the folders from https://doi.org/10.7910/DVN/0IQ7GV and set $${\color{blue}topfolder:\color{green}'path/to/sessions'}$$ for every animal in `configs/config.yaml`.
> Note: the raw `.ap.bin` and `.lf.bin` files are not included in this dataset due to their size.

## Figure → script → data

Most figure scripts have three flags at the top:

- `RECALCULATE=True` recomputes everything from the per-session data. This is slow and needs the Dataverse files.
- `SAVE=True` writes the result to `preprocessed/`.
- `LOAD=True` (the default) loads the saved result from `preprocessed/`, so the figure can be made without the per-session data.

| Figure | Script | Data in `preprocessed/` |
|---|---|---|
| 1b–d | `01_Overview_figure.py` | needs per-session data (see dataset https://doi.org/10.7910/DVN/0IQ7GV) |
| 2a–h | `Firingproperties_plot.py` (plots), `Firingproperties_stats.py` (statistics) | `AllFiringProperties.csv` | 
| 2b | `Fig2b_swr_modulation_traces.py` | `processed/awake/ripple_modulationPFC.hdf5` in every data folder (see dataset https://doi.org/10.7910/DVN/0IQ7GV) | 
| 3a | `Firingproperties_plot.py` | `AllFiringProperties.csv` |
| 3b–f | `Firingproperties_plot.py`, `Firingproperties_stats.py` | `AllFiringProperties.csv` | 
| 4b, S4b | `prediction_accuracy.py` | `prediction_accuracy.pkl`, `HCprediction_accuracy.pkl` |
| 4c | `prediction_vs_learning.py` | `prediction_vs_learning.pkl`, `HCprediction_vs_learning.pkl` | 
| 4d | `prediction_distribution.py` | `prediction_distribution.pkl`, `prediction_distribution_SWR-*.pkl` |
| 4e | `prediction_overlap.py` | `prediction_overlap_between_regions.pkl` | 
| 5a, 5c–d | `predictive_nonpredictive_HPClfp.py` (`region='PFC'`) | `prediction_HPC_LFP.pkl` | 
| 5b | `predictive_nonpredictive_spiking.py` (`region='PFC'`) | `predictive_spikerates.pkl` | 
| 6a, 6c–d | `predictive_nonpredictive_HPClfp.py` (`region='HC'`) | `HCprediction_HPC_LFP.pkl` | 
| 6b | `predictive_nonpredictive_spiking.py` (`region='HC'`) | `HCpredictive_spikerates.pkl` | 

### Preprocessing pipeline (run once per session, needs the per-session data)

Run each step from the repository root as a module, for example `python -m functions.decoding`.

| Script | What it does |
|---|---|
| `functions/Time_alignment.py` | aligns the neural and video clocks using the Arduino sync pulses |
| `functions/construct_graph_maze.py` | linearises positions on the plus maze |
| `functions/decoding.py` | trains the clusterless Bayesian decoder and decodes position |
| `functions/save_decoded_trials_trajectories.py` | saves decoded trials per trajectory |
| `functions/save_trials_ripples_decoded.py` | saves trials, SWRs and decoded segments (`decoded_trials.pkl`) |
| `functions/save_thetaphasepertrial.py` | saves the hippocampal theta phase per trial |
| `Firingproperties_csv.py` | computes all per-cluster properties → `preprocessed/AllFiringProperties.csv` |

## Statistics

`functions/utilities.py` → `getstats` / `simplestats`. Values are averaged per session (per subregion where relevant), and tests are run across sessions. Normality is checked with a Shapiro–Wilk test, which decides between parametric and non-parametric tests.

## License

GNU General Public License v3.0 (GPL-3.0), the same license as the bundled `fklab` code.

## Citation

If you use this code or data, please cite the paper:

> den Bakker, H. & Kloosterman, F. Neurons in the medial prefrontal cortex that are not
> modulated by hippocampal sharp-wave ripples show stronger spatial tuning and
> choice-related activity. *eLife* (2026). https://doi.org/10.7554/eLife.104254

Code: archived on Zenodo, https://doi.org/10.5281/zenodo.25372146 (version used in the paper: v1.0.3)
Data: Harvard Dataverse, https://doi.org/10.7910/DVN/0IQ7GV
