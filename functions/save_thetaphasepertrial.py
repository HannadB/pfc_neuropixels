# -*- coding: utf-8 -*-
"""
Created on Wed Feb 26 11:32:47 2025

@author: hanna
"""

from glob import glob
import numpy as np
import yaml
from fklab.signals.time_alignment import TimeAlignment
from pathlib import Path
from fklab.io import spikeGLX
import scipy.signal as scipysignal
import fklab.signals.filter.filter as fklabfilter
import fklab.segments as fklabsegments
import h5py
import pandas as pd
import pickle

#%% load functions

def get_parameters(animal):

    with open("configs/config.yaml", "r") as file:
        config = yaml.unsafe_load(file)

    return config[animal]


def concatenate_sessions(session, params):
    date = params["Alldates"][session]
    folder = params["topfolder"]
    allfolders = glob(folder + "/*/")
    if "concat" in date:
        tempfolders = [s for s in allfolders if date[0:-6] in s]  # the list of folders with this date
        folders = np.sort(tempfolders)[0:-1]  # the list of folders except for the concat folder
        folder = np.sort(tempfolders)[-1]  # the concat folder
    else:
        folders = [ s for s in allfolders if date in s]  # the list of folders (is only one in non-concat sessions)
        folder = folders[ 0 ]  # the folder of the current session (where to find the trialtimes and spikesorting results)

    return folders, folder

def get_glx_info(params,region,folders,**kwargs):
    
    """optional input: Type ('ap' or 'lf') - default is ap """
    if len(kwargs.values())>0:
        Type = kwargs['Type']
    else:
        Type = 'ap'
    # get the metafiles from neuropixels so we know how many samples were in each recording (only important for concatenated sessions)
    metapathnames = glob(folders[0] + "neuropixels/*."+Type+".meta")
    serialnumbers = [spikeGLX.readMeta(Path(file))["imDatPrb_sn"] for file in metapathnames]
    filenr = int(np.flatnonzero([SN == params["sn_"+region] for SN in serialnumbers]))  # probe 1 or probe 0
    filetimesecs = [spikeGLX.readMeta(Path(glob(folder + "neuropixels/*" + str(filenr) + "."+Type+".meta")[0]))["fileTimeSecs"] for folder in folders ]
    glx_recordingtimes = np.cumsum(np.hstack((0, np.hstack(filetimesecs).astype(float))))
    fs_glx = int(spikeGLX.readMeta(Path(metapathnames[0]))["imSampRate"])

    return filenr,fs_glx,glx_recordingtimes

def get_thetaphasepertrial(lfpregion,params,SESSION,sessionnumbers,trials):
    
    """ inputs:
        lfpregion  - (str) 'PFC' or 'HC' - region of which to check the theta phase
        params     - (dict) parameters of this animal
        SESSION    - (int) session number (of all dates)
        sesionnumbers - (array) array of size N trials with all zeros in case of non-concatenated files, and otherwise the sessionnumbers per trial
        trials     - (segment) the trials in nlx time

        outputs:
        theta_time - (list) list of size N trials, with in each trial the timestamps
        theta_phase - (list)  list of size N trials, with in each trial the theta phase (-pi to pi)
        """
        
    date = params["Alldates"][SESSION]
    folders, folder = concatenate_sessions(SESSION, params)
    
    channame = params['channames_ripples'][0] if lfpregion=='HC' else params['channames_PFC'][0]
    
    # Neuropixels data for ripple detection - get the file nr (probe 0 or probe 1), the sampling rate, and the total recording time per folder (in case of concatenated sessions)
    filenr,fs_glx,glx_recordingtimes = get_glx_info(params,region=lfpregion,folders=folders,Type="ap")
    catgtfolder = folder + "neuropixels" if "concat" in date else glob(folder + "processed/catgt*")[0]
    glx_data = spikeGLX.Glx(Path(glob(catgtfolder+"/*.imec" + str(filenr) + ".ap.bin")[0]))

    ta = [TimeAlignment.load(f + "/processed/time_alignment_ap_"+lfpregion+".h5") for f in folders ]
  
    theta_time=[[] for N in range(len(trials)) ] #one list for each trial
    theta_phase=[[] for N in range(len(trials)) ]

    for TRIAL in range(len(trials)):
        # get the right time ranges per trial in neuropixels time
        tr = ta[int(sessionnumbers[TRIAL])].time_map("npx", [trials.start[TRIAL], trials.stop[TRIAL]],interpolate_gap=True)  # time range in neuropixels time
        timerange = tr + glx_recordingtimes[int(sessionnumbers[TRIAL])] #in case of concatenated sessions, add the recording time, otherwise, add 0
        
        if len(np.flatnonzero(np.isnan(timerange)))==0: #there should be no NaNs in the time alignment for this trial
            
            LFP_epoch_data = glx_data.get_data(channel_index=channame, time_range=timerange)[0] #open the lfp data
            if len(LFP_epoch_data)>0:
                theta = fklabfilter.apply_filter(LFP_epoch_data, band="theta", fs=fs_glx) # filter in theta band
    
                theta_phase[TRIAL] = np.angle( scipysignal.hilbert(theta) ) # compute phase
                theta_time[TRIAL] = np.arange(0, len(theta_phase[TRIAL])) / fs_glx + trials.start[TRIAL]
            
            else:
                print('epoch data empty')
        else:
            print('NaNs in time alignment')
        
    return theta_time,theta_phase

#%% loop through animals and save the theta phase of the hippocampal lfp

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
indextype="awake"
region="HC"

for animal in animals:

    params = get_parameters(animal)
    
    for SESSION in range(len(params['Decodingdates_'+region])):
        # Get the right folders
        date = params['Decodingdates_'+region][SESSION]
        session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
        folders, folder = concatenate_sessions(session_number, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
        #filenr,fs_glx,glx_recordingtimes = utilities.get_glx_info(params,region,folders)
        sessionnumbers = trialtimes['Session'].values if 'Session' in trialtimes.keys() else np.zeros(len(trialtimes)).astype(int)
        
        ripple_file_name = save_folder+'/ripple_segments.hdf5'
        if not Path(ripple_file_name).exists():
            print(animal+" session "+str(SESSION)+" no SWRs found")
            continue #skip if there were no ripples / no HPC probe

        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklabsegments.Segment(h5f['trials'][:])

        """ get the theta phase of hippocampal LFP """
        theta_file_name = save_folder+"HCtheta.pkl"
        if Path(theta_file_name).exists():
            print(animal+" session "+str(SESSION)+" theta file already exists")
        else:
            
            HCtheta_time,HCtheta_phase = get_thetaphasepertrial('HC',params,session_number,sessionnumbers,trials) 
        
            # Save the theta time and phase
            dictionary_data = {"HCtheta_time": HCtheta_time,
                               "HCtheta_phase": HCtheta_phase}
    
            with open(theta_file_name, "wb") as pkl:
                pickle.dump(dictionary_data, pkl)  
    
            print(animal+", session "+str(SESSION)+"/"+str(len(params['Decodingdates_'+region]))+" done")