# pfc_neuropixels

Analysis code for:

> [Authors] ([year]). [Title]. *eLife* [volume]:RP104254. https://doi.org/[DOI]

Simultaneous Neuropixels 1.0 recordings from rat medial prefrontal cortex (dorsal and ventral) and dorsal hippocampus (CA1) during a plus-maze rule-switching task.

## Data

| What | Where |
|---|---|
| Kilosort output and decoders per session | [Harvard Dataverse DOI] |
| Intermediate results used to make the figures (`.csv`, `.pkl`) | `preprocessed/` in this repository |

## Installation

Open a terminal (Linux/macOS) or an Anaconda Prompt (Windows), go to the repository folder and run:

```
conda env create -f environment.yml
conda activate pfc_neuropixels
```

The Kloosterman lab toolbox `fklab` (v1.11.0) is included in the `fklab/` folder, so it doesn't need to be installed separately (see `fklab/README.md`).

**Linux/macOS only:** build the compiled Radon transform once. On Windows, a prebuilt version for Python 3.7 is already included.

```
python setup.py build_ext --inplace
```

To use Spyder in this environment: `conda install -c conda-forge spyder`.

Run every script from the repository root, for example `python Firingproperties_stats.py`. Paths to `configs/`, `preprocessed/` and `fklab/` are relative to the root. In Spyder, set the working directory to the repository folder.

The figure scripts run with the files in `preprocessed/`. The preprocessing pipeline also needs the per-session data, a path set in `configs/config.yaml`, and the lab's decoder library `compressed_kde` (`fklab.decode`), which isn't included.

## Figure → script → data

Most figure scripts have three flags at the top:

- `RECALCULATE=True` recomputes everything from the per-session data. This is slow and needs the Dataverse files.
- `SAVE=True` writes the result to `preprocessed/`.
- `LOAD=True` (the default) loads the saved result from `preprocessed/`, so the figure can be made without the per-session data.

| Figure | Script | Data in `preprocessed/` | Status |
|---|---|---|---|
| 1b–d | `01_Overview_figure.py` | needs per-session data | needs per-session data |
| 2a–h | `Firingproperties_plot.py` (plots), `Firingproperties_stats.py` (statistics) | `AllFiringProperties.csv` | ✅ reproduces, except SWR-modulated vs -unmodulated theta locking (53.6% vs 34.0%, p = .002; paper: 55.4% vs 33.5%, p < .001) |
| 3a | `Firingproperties_plot.py` | `spatial_ratemap.pkl` ❌ missing | example rate maps can't be plotted yet |
| 3b–f | `Firingproperties_plot.py`, `Firingproperties_stats.py` | `AllFiringProperties.csv` | ✅ statistics reproduce. ⚠️ `Firingproperties_stats.py` stops at line ~305 (unknown column `headdirindex`) |
| 4b, S4b | `prediction_accuracy.py` | `prediction_accuracy.pkl`, `HCprediction_accuracy.pkl` | not checked |
| 4c | `prediction_vs_learning.py` | `prediction_vs_learning.pkl`, `HCprediction_vs_learning.pkl` | ✅ means reproduce. ⚠️ the allocentric lag isn't significant (exact Wilcoxon p = .0625) |
| 4d | `prediction_distribution_stats.py` (rebuilt from the saved outputs; the original script was lost) | `prediction_distribution.pkl`, `prediction_distribution_SWR-*.pkl` | ✅ all p-values reproduce. ⚠️ the F values in the paper are wrong |
| 4e | ❌ script missing | `prediction_overlap_between_regions.pkl` | ⚠️ the real overlap values reproduce (centre segment: local 10.10%, alternative 0.11%, upcoming 0.48%). The shuffled values and the script that made the figure are missing |
| 5a, 5c–d | `predictive_nonpredictive_HPClfp.py` (`region='PFC'`) | `prediction_HPC_LFP.pkl` | not checked |
| 5b | `predictive_nonpredictive_spiking_HPC.py` (`region='PFC'`) | `predictive_spikerates_HPC.pkl` | ⚠️ same pattern as the paper, but different numbers. The version behind the paper is missing |
| 6a, 6c–d | `predictive_nonpredictive_HPClfp.py` (`region='HC'`) | `HCprediction_HPC_LFP.pkl` | not checked |
| 6b | `predictive_nonpredictive_spiking_HPC.py` (`region='HC'`) | `HCpredictive_spikerates_HPC.pkl` | ⚠️ close to the paper. Needs paired tests (excited p = .015, inhibited p = .022, unmodulated p = .56) |

The `_HPC` suffix on the spike-rate files means they were made by `predictive_nonpredictive_spiking_HPC.py`. The spikes are from mPFC neurons in both files.

### Preprocessing pipeline (run once per session, needs the per-session data)

Run each step from the repository root as a module, for example `python -m functions.decoding`.

| Script | What it does |
|---|---|
| `functions/Time_alignment.py` | aligns the neural and video clocks using the Arduino sync pulses |
| `functions/construct_graph_maze.py` | linearises positions on the plus maze |
| `functions/decoding.py` | trains the clusterless Bayesian decoder and decodes position |
| `functions/save_decoded_trials_trajectories.py` | saves decoded trials per trajectory |
| `functions/save_trials_ripples_replay.py` | saves trials, SWRs and decoded segments (`decoded_trials.pkl`) |
| `functions/save_thetaphasepertrial.py` | saves the hippocampal theta phase per trial |
| `Firingproperties_csv.py` | computes all per-cluster properties → `preprocessed/AllFiringProperties.csv` |

## Statistics

`functions/utilities.py` → `getstats` / `simplestats`. Values are averaged per session (per subregion where relevant), and tests are run across sessions. Normality is checked with a Shapiro–Wilk test, which decides between parametric and non-parametric tests.

## License

GNU General Public License v3.0 (GPL-3.0), the same license as the bundled `fklab` code.

## Citation

If you use this code, please cite the paper above and the code archive: [Zenodo DOI].
