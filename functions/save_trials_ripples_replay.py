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
import fklab.replay
from fklab.io import spikeGLX
from fklab.signals.time_alignment import TimeAlignment
#import fklab.signals.filter.filter as fklabfilter
import matplotlib.pyplot as plt
import pickle
import pfc_tt
import functools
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

#%% Loop through all sessions and save the replay classification for each immobility epoch of >100ms

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
region='HC'
settings = utilities.get_decodingsettings(region)
#parameters for particle filter
traject_options = settings['traject_options']
indextype = 'awake'

m='hellinger' #method of choice
s='pseudo x arms and flip' #shuffle of choice

plot_full = False #whether to plot the full immobility periods (with selected epochs highlighted)
plot_selected=False #whether to plot the selected epochs that are considered for further analysis based on their hellinger score
plot_significant=False #whether to plot the significant replay trajectories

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
        
        # use the factory function to create our data building function for the data
        feature_selection = np.array( [ bool(feature) for feature in settings['feature_selection']] )
        build_data = utilities.data_build_factory(
            decode_bin=settings['decode_bin_replay'], #use double the bin size?
            event_time=tt_time,   #these are the spike times from this indextype (e.g. ITI)
            event_data=[xx[:,feature_selection] for xx in tt_feat] ) #these are the spike features from this indextype (e.g. ITI)

        #load trial information (= awake)
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])

        #load trials nlx time (=current indextype - awake,ITI or sleep)
        with h5py.File(save_folder+'trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
            
        """assign 'immobility epochs' based on a speed criterion of <5cm/s"""
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)
        Scalingfactorpath = plusmaze['maze']['shapes']['track']['shape'].pathlength/ (settings['armlength']*settings['narms'])
        ## Behavioral data (localize output)
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        behavior_velocity = np.hstack([behavior[FOLDER]["velocity"][:] for FOLDER in range(len(behavior))])
        behavior_velocity = abs(behavior_velocity)/Scalingfactorpath
        #get immobility epochs
        immo_epochs = fklab.segments.Segment.fromlogical(behavior_velocity < settings['immo_speed_threshold'] ,behavior_time)
        immo_epochs = fklab.segments.Segment( np.vstack( [ immo_epochs.intersection(trials[TRIAL]) for TRIAL in range(len(trials)) ] ))
        immo_epochs = immo_epochs[ np.flatnonzero(immo_epochs.duration>0.1)]
        
        """decode the activity of each immobility epoch of at least 100 ms"""
        replay = []
        replay_timebins = []
        for EPOCH in range(len(immo_epochs)): #for each immobility period

            decode_segments, data = build_data(immo_epochs[EPOCH])
            
            posterior = [ decoder.decode( x, settings['decode_bin_replay'], True ) for x in data ]
            posterior = np.vstack(posterior)
            
            replay.append( posterior )
            replay_timebins.append( decode_segments )

        #% load maze constructed during decoding (with equal arms)
        with open(folder + "processed/graph_maze.yaml", "r") as file: 
              graph_maze = yaml.unsafe_load(file)  
        
        maze_data, maze_converter = fklab.decode_tools.prepare_maze_for_encoding(graph_maze,dx=settings['grid_resolution'],oversampling=settings['grid_resolution'] / settings['fine_grid_resolution'])
        pos_space, pos_grid = fklab.decode_tools.space_and_grid_from_maze(maze_data, bandwidth=settings['pos_bw'], direction=False)
        
        trajectory_fit, extra = pfc_tt.replay.setup_trajectory_fit(
            graph_maze, likelihood_grid = pos_grid.points().ravel(),
            return_full=True, **traject_options)
        
        fit_result, options = pfc_tt.replay.compute_trajectory_fit(
            data=replay, fitter=trajectory_fit.fit,
            bandwidth=traject_options['posterior_bandwidth'],
            metrics = traject_options['metrics'],
            folder=Path(save_folder_region), #label="step{}".format(traject_options['stepsize']),
            recompute=True, parallel=True, save=False)

        candidates = [ fit_result[P].posteriors for P in range(len(replay)) ]
        newreplay,timebins = utilities.hellinger_sliding(replay,replay_timebins,candidates,
                              window_size=5,cutoff_score=0.50,
                              save=True,save_folder=save_folder_region)
                        
        """ then take the selected time windows (based on the hellinger score) and perform the fitting and shuffles """                   
        fit_result, options = pfc_tt.replay.compute_trajectory_fit(
            data=newreplay, fitter=trajectory_fit.fit,
            bandwidth=traject_options['posterior_bandwidth'],
            metrics = traject_options['metrics'],
            folder=Path(save_folder_region), #label="step{}".format(traject_options['stepsize']),
            recompute=True, parallel=True, save=True)
        
        # concatenate all posteriors
        population = np.concatenate(newreplay, axis=0)
        # determine the unique number of time bins across all candidate events
        unique_nbins = np.unique([k.shape[0] for k in newreplay])
        
        #do two different shuffles
        fcn_pseudo = functools.partial(fklab.replay.rand_pseudo, population) #pseudo shuffle function
        fcn_armsflip = functools.partial(pfc_tt.utilities.shuffle_arms, arm_shuffle='all arms', flip=True) #arms and flip function
        
        pseudo_result, options = pfc_tt.replay.compute_trajectory_fit(
            data=unique_nbins, fitter=trajectory_fit.fit,
            bandwidth=traject_options['posterior_bandwidth'],
            metrics = traject_options['metrics'],
            folder=Path(save_folder_region), label='pseudo_shuffle',
            shuffle_fcn=fcn_pseudo, keys=unique_nbins,
            nshuffles=traject_options['nshuffles'],
            recompute=True, parallel=True, save=True)
        
        shuffle_result = {}            
        shuffle_result['pseudo'] = [pseudo_result[k.shape[0]] for k in newreplay]
            
        shuffle_result['arms and flip'], options = pfc_tt.replay.compute_trajectory_fit(
            data=newreplay, fitter=trajectory_fit.fit,
            bandwidth=traject_options['posterior_bandwidth'],
            metrics = traject_options['metrics'],
            folder=Path(save_folder_region), label='arms and flip',
            shuffle_fcn=fcn_armsflip,
            nshuffles=traject_options['nshuffles'],
            recompute=True, parallel=True, save=True)
        
        """ get the suffle stats """
        #get the significant trajectories            
        shuffle_stats = pfc_tt.replay.compute_shuffle_statistics(
            fit_result, shuffle_result, metrics=traject_options['metrics'],
            pval_combine_method='fisher', alpha=0.01)
        Rindex = np.flatnonzero( shuffle_stats['significant'][s][m] ) #each significant reply
        print( animal+' session '+str(SESSION)+' '+str(len(Rindex))+' significant trajectories found')
        
        if plot_full:
            for N in range(10):
                plt.figure(dpi=400)
                plt.imshow(replay[N].T,cmap='Greys',aspect='auto',origin='lower',extent=[replay_timebins[N].start[0],replay_timebins[N].stop[-1],0,240])     
                for BIN in range(len(timebins)):
                    if timebins[BIN].start[0] >= replay_timebins[N].start[0] and timebins[BIN].stop[-1] <= replay_timebins[N].stop[-1]:
                        color = 'green' if BIN in Rindex else 'b'
                        plt.axvspan( timebins[BIN].start[0], timebins[BIN].stop[-1],color=color,alpha=0.3 )
                plt.title('immobility epoch '+str(N))
                plt.xlabel('Time (s)')
                plt.ylabel('Position (cm)')
                plt.yticks([0,60,120,180,240])
                plt.show()
        
        if plot_selected:
            for BIN in range(len(timebins)):
                plt.figure(dpi=400)
                plt.title('Selected epoch '+str(BIN))
                plt.imshow(newreplay[BIN].T,cmap='Greys',aspect='auto',origin='lower',extent=[timebins[BIN].start[0],timebins[BIN].stop[-1],0,240])     
                plt.xlabel('Time (s)')
                plt.ylabel('Position (cm)')
                plt.yticks([0,60,120,180,240])
                plt.show()
                
        if plot_significant:
            
            for R in Rindex:

                coverage, coverage_per_arm = pfc_tt.replay.trajectory_coverage(fit_result[R].peaks, extra['DL'])
                trajectory_length=len(np.flatnonzero(coverage))*settings['grid_resolution']
                
                plt.figure(dpi=400)
                plt.title(animal+' session '+str(SESSION)+'. Trajectory length: '+str(trajectory_length)+' cm.')
                #plt.title('Ripple '+str(R)+' trajectory length: '+str(trajectory_length)+' cm')
                temptimebins = np.arange(0,newreplay[R].shape[0]) * settings['decode_bin_replay']
                posbins = np.arange(0,240,settings['grid_resolution'])
                
                plt.imshow(newreplay[R].T,extent=[temptimebins[0],temptimebins[-1],posbins[0],posbins[-1]],cmap='Greys',aspect='auto',origin='lower',vmin=0)
                
                plt.plot(temptimebins,fit_result[R].peaks*settings['grid_resolution'],'b',marker='o')
                plt.yticks( [0,60,120,180,240] )
                plt.colorbar()
                plt.show()
                
        print('Session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      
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
    
