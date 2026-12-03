#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 27 13:32:04 2022

@author: hanna
"""

# import libraries:
import numpy as np
import h5py 
import fklab.utilities.yaml as yaml #import tools to parse YAML
import fklab.geometry.shapes # to recognize YAML representations of shapes
import fklab.segments # import utilities to wpork with time segments
import pandas as pd
from glob import glob
from pathlib import Path
from fklab.io.neuralynx.nlx_sync import nlx_start_recording_time
import functions.utilities as utilities
from fklab.io import spikeGLX
from fklab.signals.time_alignment import TimeAlignment
#import fklab.signals.filter.filter as fklabfilter
import matplotlib.pyplot as plt
import pickle
from compressed_kde.decode import Decoder
import fklab.decode_tools as decode_tools

import warnings
warnings.filterwarnings("ignore")

#%% set parameters

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
#timecutoff = 45 #time cutoff for ITIs (to make the time equal between correct and incorrect ITIs)
indextypes = ['awake','ITI','sleep']
duration_threshold_ripples=0.03

#%% Loop through all sessions to save the extended trial times in neuralynx time

for animal in animals:

    params = utilities.get_parameters(animal)
    if len(params['postsleep']) != len(params['Alldates']) or len(params['presleep']) != len(params['Alldates']):
        print('problem postsleep '+animal)
        
    for SESSION in range(len(params['Alldates'])):

        folders, folder = utilities.concatenate_sessions(SESSION, params)
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
        
        for indextype in indextypes: #awake, ITI and post-task sleep
                
            if indextype=='awake' or indextype=='ITI': #extend the trials based on position
                
                ## Maze data
                with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
                      plusmaze = yaml.load(file)
                     
                ## Behavioral data (localize output)
                positionhdf = "processed/epochs/training/position.hdf5"
                behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
                behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
                xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
                Areas = utilities.get_areas(plusmaze,xypos)
  
                trials = utilities.get_trials(trialtimes,folders,behavior_time=behavior_time,Areas=Areas,indextype=indextype )

            elif indextype=='sleep':
                
                zerotime = nlx_start_recording_time(Path(folders[-1] + "neuralynx/Events.nev")) #take the zerotime from the last recording file if the session was concatenated
                startsleep = trialtimes['End_s'][len(trialtimes)-1]+10+zerotime #the end of the last trial + 10 seconds to make sure the animal is off the maze
                postsleepmins = params['postsleep'][SESSION]
                if postsleepmins==0:
                    continue
                """ two exceptions that I don't know how to code for: 
                    - Ignacio 2021-02-24 : post sleep starts after 18 minutes (but there are no trials)
                    - Ignacio 2021-02-25: post sleep starts immediately with the last video
                    """
                if animal=="Ignacio" and params["Alldates"][SESSION]=="2021-02-24_concat":
                    startsleep = 18 + zerotime
                if animal=="Ignacio" and params["Alldates"][SESSION]=="2021-02-25_concat":
                    startsleep = zerotime 
                trials = fklab.segments.Segment([startsleep,startsleep+postsleepmins*60])

            save_folder = folder+"processed/"+indextype+"/"
            # create destination folder for saving
            if not Path(save_folder).exists():
                Path(save_folder).mkdir(parents=True)
            #save trials    
            with h5py.File(save_folder+'/trials.hdf5', 'w') as h5f: 
                h5f.create_dataset('trials', data=trials)
            
        print('Session '+str(SESSION)+'/'+str(len(params['Alldates']))+' done')      
    print(animal+' done')       

#%% loop through all sessions to detect and save ripples

animals = ["Collin","Dave","Eric","Felix","Ignacio"] #Andy does not have ripples
indextypes=["ITI","sleep"]

for animal in animals:

    params = utilities.get_parameters(animal)

    for SESSION in range(len(params['Alldates'])):
        
        date=params['Alldates'][SESSION]
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])

        # Neuropixels data for ripple detection - get the file nr (probe 0 or probe 1), the sampling rate, and the total recording time per folder (in case of concatenated sessions)
        filenrHC,fs_glx,glx_recordingtimes = utilities.get_glx_info(params,region='HC',folders=folders,Type="ap")
        catgtfolder = folder + "neuropixels" if "concat" in date else glob(folder + "processed/catgt*")[0]
        glx_data = spikeGLX.Glx(Path(glob(catgtfolder+"/*.imec" + str(filenrHC) + ".ap.bin")[0]))
        sessionnumbers = (trialtimes["Session"][:].values if "Session" in trialtimes.keys() else np.zeros(len(trialtimes)).astype(int))
        
        taHC = [TimeAlignment.load(f + "/processed/time_alignment_ap_HC.h5") for f in folders ]
        
        for indextype in indextypes: #awake, ITI and post-task sleep
        
            save_folder = folder+"processed/"+indextype+"/"
            
            if indextype=='sleep' and params['postsleep'][SESSION]==0:
                print(animal+' '+date+' no trials sleep')
                continue
            
            #load trials
            with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
                trials=fklab.segments.Segment(h5f['trials'][:])
                
            sessionnumbers = [sessionnumbers[-1]] if indextype=='sleep' else sessionnumbers
            ripple_segments = utilities.ripple_detection_contrast(glx_data,params['channames_ripples'],trials,
                                                            taHC,fs_glx,duration_threshold_ripples,
                                                            threshold=[0.5,9],glx_recordingtimes=glx_recordingtimes,sessionnumbers=sessionnumbers)
            #remove "ripples" of longer than 1 second (= noise )
            ripple_segments = fklab.segments.Segment(np.vstack(ripple_segments))
            ripple_segments = np.vstack(ripple_segments)[np.flatnonzero(ripple_segments.duration<1)]
            
            print(indextype+': '+str(len(ripple_segments))+' ripples found') 
            
            #save ripples    
            with h5py.File(save_folder+'ripple_segments.hdf5', 'w') as h5f: 
                h5f.create_dataset('ripple_segments', data=ripple_segments )
            
        print('Session '+str(SESSION)+'/'+str(len(params['Alldates']))+' done')      
    print(animal+' done')          

#%% Save the decoded positions on the maze for each trial

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
region='PFC'
settings = utilities.get_decodingsettings(region)

indextype = 'awake'

decode_bin = 0.05 #settings['decode_bin'] #decode bin: 0.1 - use 0.2 instead?

for animal in animals:

    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params['Decodingdates_'+region])):

        # Get the right folders
        date = params['Decodingdates_'+region][SESSION]
        session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
        folders, folder = utilities.concatenate_sessions(session_number, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        if region=='PFC':
            save_folder_region=save_folder
        else: #save the HC results in a separate folder so the results don't get overwritten
            save_folder_region = folder+"processed/"+indextype+"/"+region+"/"
            if not Path(save_folder_region).exists():
                Path(save_folder_region).mkdir(parents=True)

        """load decoder and spike times"""
        #load the previously save spike features
        with open(save_folder+"/Decoding_data_"+region+".pkl", "rb") as file:
            Decoding_data= pickle.load(file)
        tt_time = Decoding_data["event_time"]
        tt_feat = Decoding_data["event_data"]
        
        #load the decoder (this is the decoder built from awake data, which should be used also for ITI and sleep)
        decoderloc = folder+"processed/Decoder_"+region+".hdf5"
        decoder = Decoder.load_from_hdf5(decoderloc)
            
        #use the original trial times (without extended period on the reward platforms
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])

        # use the factory function to create our data building function for the data
        feature_selection = np.array( [ bool(feature) for feature in settings['feature_selection']] )

        #load the behavioral data
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        
        with h5py.File(folder + "processed/linear_pos.hdf5", "r") as file:
            linear_pos = file['linear_pos'][:]
        
        """decode the activity of each full trial"""
        posteriors = []
        posterior_timebins = []
        real_positions = []
        for TRIAL in range(len(trialtimes)): #for each trial
            
            trialsegment = fklab.segments.Segment( [trialtimes['Begin_s'][TRIAL]+trialtimes['NLX_offset'][TRIAL],
                                                    trialtimes['End_s'][TRIAL]+trialtimes['NLX_offset'][TRIAL]] )

            decode_segments, data,applied_decode_bin = decode_tools.build_data(
                        event_time=tt_time,
                        event_data=[xx[:,feature_selection] for xx in tt_feat],
                        decode_bin=decode_bin, 
                        overlap=0.8,
                        epochs=trialsegment)
            
            posterior = [ decoder.decode( x, decode_bin , True ) for x in data ]
            
            posteriors.append( np.vstack(posterior) )
            posterior_timebins.append( decode_segments )
            
            #for each time bin of the decoded segments, find the real linearized position on the maze
            closestbins = [ np.argmin(abs(decode_segments.center[BIN]-behavior_time)) for BIN in range(len(decode_segments)) ]
            real_positions.append( linear_pos[closestbins] )
           
        # Save the decoded trials
        dictionary_data = {"posteriors": posteriors,
                           "posterior_timebins": posterior_timebins,
                           "real_positions": real_positions }

        with open(save_folder_region+"decoded_trials.pkl", "wb") as Decoding_data:
            pickle.dump(dictionary_data, Decoding_data)   

            
        print('Session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      
    print(animal+' done') 
    
