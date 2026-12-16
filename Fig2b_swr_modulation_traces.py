"""
Fig. 2b: average SWR modulation of SWR-excited and SWR-inhibited neurons in the dorsal and
ventral mPFC.

- Only SWR-modulated neurons are used (awake_ripplemodulation_pval < .05). They are split into
  SWR-excited and SWR-inhibited by the sign of their peak z-score (awake_ripplemodulation_zscore),
  as in Firingproperties_plot.py. Excited and inhibited traces are plotted separately; inhibited
  traces are not inverted.
- Each neuron's z-scored SWR response is saved per session in processed/awake/ripple_modulationPFC.hdf5.
  Traces are first averaged over neurons within each session, per subregion and modulation type.
- For each modulation type, only sessions with such neurons in both the dorsal and the ventral mPFC
  are used (paired, as in the dorsal-ventral tests); the plot shows mean +/- SEM across sessions.
- Bad clusters and fast-spiking interneurons are excluded, as in Firingproperties_plot.py.
"""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from functions import utilities

#%% general parameters

subregions = ['dorsal', 'ventral']
modtypes = ['excited', 'inhibited']

indextype = 'awake'
figurefolder = 'figures/'
savefigs = True

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

dpi=600 #the dpi for the figures


allclusters = pd.read_csv('preprocessed/AllFiringProperties.csv')

#%% get traces

traces = {(sub, mod): [] for sub in subregions for mod in modtypes}   # one mean trace per session
nsessions = {mod: 0 for mod in modtypes}
timebins = None

for (animal, session), dfs in allclusters.groupby(['animal', 'session'], sort=False):
    params = utilities.get_parameters(animal)
    _, folder = utilities.concatenate_sessions(int(session), params)
    h5file = Path(folder + 'processed/' + indextype + '/ripple_modulationPFC.hdf5')
    if not h5file.exists():
        continue

    with h5py.File(h5file, 'r') as h5f:
        zvectors = h5f['ripple_modulation'][:]
        depths = h5f['depths'][:]
        timebins = h5f['time_bins'][:]

    # rows of the hdf5 file = clusters on the PFC probe, in the order of the session's csv
    pfcrows = dfs[dfs['region'] != 'HC'].reset_index(drop=True)
    if len(pfcrows) != len(zvectors) or not np.allclose(pfcrows['depth'].values, depths, equal_nan=True):
        print(f'{animal} session {session}: clusters do not match the hdf5 file, skipped')
        continue

    # same exclusions as in Firingproperties_plot.py, and only SWR-modulated neurons
    keep = (pfcrows['quality_label'].notna()
            & (pfcrows['fast_interneurons'] != 1)
            & (pfcrows[indextype + '_ripplemodulation_pval'] < 0.05))
    peak = pfcrows[indextype + '_ripplemodulation_zscore']
    modmask = {'excited': peak >= 0, 'inhibited': peak < 0}

    for mod in modtypes:
        sessiontraces = {}
        for sub in subregions:
            rows = np.flatnonzero(keep & modmask[mod] & (pfcrows['region_dv'] == sub))
            data = zvectors[rows]
            data = data[~np.isnan(data).any(axis=1)]
            if len(data) > 0:
                sessiontraces[sub] = np.mean(data,axis=0)
        if len(sessiontraces) == 2:       # paired: this type of neuron recorded in both subregions
            for sub in subregions:
                traces[(sub, mod)].append(sessiontraces[sub])
            nsessions[mod] += 1

for mod in modtypes:
    print(f'SWR-{mod}: {nsessions[mod]} sessions with neurons in both dorsal and ventral mPFC')

#%% plot

colorssub = {'dorsal': 'olive', 'ventral': 'steelblue'}

t = timebins + np.diff(timebins).mean() / 2      # bin centers (s)
plt.figure(dpi=dpi,figsize=(5.5,5))
for mod in modtypes:
    for sub in subregions:
        data = np.vstack(traces[(sub, mod)])
        mean = np.mean(data,axis=0)
        sem = data.std(axis=0, ddof=1) / np.sqrt(len(data))
        plt.plot(t, mean, color=colorssub[sub])
        plt.fill_between(t, mean - sem, mean + sem, color=colorssub[sub], alpha=0.25, linewidth=0)

plt.xlim(-0.5,0.5)
plt.axvspan(0,0.1,color='k',alpha=0.1)
plt.axhline(0, color='k', linewidth=0.5)
plt.xlabel('Time from SWR onset (s)')
plt.ylabel('SWR modulation (z-score)')

plt.tight_layout()
if savefigs:
    plt.savefig(figurefolder + 'Fig_2b.svg')
plt.show()
