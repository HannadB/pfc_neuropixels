#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 31 16:01:47 2022

@author: hanna
"""

from glob import glob
from pathlib import Path
import fklab.segments  
import h5py 
import numpy as np
import pandas as pd
import scipy.interpolate
from fklab.io import spikeGLX
from fklab.signals.time_alignment import TimeAlignment
import fklab.geometry.shapes
import functions.utilities as utilities
import fklab.signals.filter.filter as fklabfilter
import pickle
import fklab.utilities.yaml as yaml
import matplotlib.pyplot as plt
import fklab.decode 

#%% Set parameters

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
region = "HC" #PFC or HC
settings = utilities.get_decodingsettings(region)

indextype = "awake" #"awake","ITI", or "sleep"

Extract_features=False #whether or not to extract the features (or load the previously saved spike features)
Create_decoder=True #whether to create the decoder (only for indextype="awake")
Load_other_decoder = []      # pass [] for just loading the current decoder
                             # pass ['N-1'] for loading the decoder from the previous session to cross-validate with the current session
                             # pass ['date'] for loading a particular decoding model (e.g. ['2019-07-17'] )
Perform_crossvalidation=True #whether or not to perform the cross-validation (only for indextype awake) - if set to True, Create_decoder must also be set to true

subregion_specific = False #whether to do the decoding from a specific subregion only
subregion = []   #'ACC','PLC', or 'ILC'

#%% Extract the features and build the decoding model

for animal in animals:

    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params['Alldates'])):
    
        # Get the right folders
        date = params['Alldates'][SESSION]
        session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
        folders, folder = utilities.concatenate_sessions(session_number, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        if Extract_features==False and not Path(save_folder+"/Decoding_data_"+region+".pkl").exists():
            continue
        
        """
        for SESSION in range(len(params['Decodingdates_'+region])):
    
            # Get the right folders
            date = params['Decodingdates_'+region][SESSION]
            session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
            folders, folder = utilities.concatenate_sessions(session_number, params)
            save_folder = folder+"processed/"+indextype+"/"
            """

        #trials        
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0]) # get the trialtimes + info per trial
        with h5py.File(save_folder+'trials.hdf5', "r") as h5f: #load trials nlx time
            trials=fklab.segments.Segment(h5f['trials'][:])

        # construct fine grid for complete track and compute squared distance matrix
        pathlength = settings['armlength']*settings['narms']
        fine_grid = np.arange(0, pathlength, settings['fine_grid_resolution'])
        fine_gridx, fine_gridy = np.meshgrid(fine_grid, fine_grid)

        ## Behavioral data (localize output)
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
        behavior_velocity = np.hstack([behavior[FOLDER]["velocity"][:] for FOLDER in range(len(behavior))])

        with h5py.File(folder + "processed/linear_pos.hdf5", "r") as file:
            linear_pos = file['linear_pos'][:]

        pos = scipy.interpolate.interp1d( fine_grid, np.arange(len(fine_grid)), kind="nearest", bounds_error=False)(linear_pos)
        linear_pos_interpolator = scipy.interpolate.interp1d(behavior_time, linear_pos, kind="nearest", bounds_error=False)
        pos_interpolator = scipy.interpolate.interp1d(behavior_time, pos, kind="nearest", bounds_error=False)

        # Neuropixels data - get the file nr (probe 0 or probe 1), the sampling rate, and the total recording time per folder (in case of concatenated sessions)
        filenr,fs_glx,glx_recordingtimes = utilities.get_glx_info(params,region,folders)
        if indextype == "sleep":
            sessionnumbers = [len(folders)-1] #for sleep, only the last recording is used in case of a concatenated session
        else:
            sessionnumbers = ( trialtimes["Session"][:].values if "Session" in trialtimes.keys() else np.zeros(len(trialtimes)).astype(int))

        # load the time alignment result
        ta = [TimeAlignment.load(folders[FOLDER] + "processed/time_alignment_ap_" + region + ".h5") for FOLDER in range(len(folders))]

        #open the data
        catgtfolder = folder + "neuropixels" if "concat" in date else glob(folder + "processed/catgt*")[0]
        glx_data = spikeGLX.Glx(Path(glob(catgtfolder + "/*.imec" + str(filenr) + ".ap.bin")[0]))

        """Feature extraction """
        if Extract_features==False:

            """Feature conversion - make a model with only one subregion """
            if subregion_specific == True:
                #load the previously saved spike features
                with open(save_folder+"/Decoding_data_"+region+".pkl", "rb") as file:
                    Decoding_data= pickle.load(file)
                tt_time_old = Decoding_data["event_time"]
                tt_feat_old = Decoding_data["event_data"]
                tt_pos_old = Decoding_data["event_pos"]
                
                tt_time = []
                tt_feat = []
                tt_pos = []      
                #get the channel depths
                path = glob(folder + "neuropixels/*.imec" + str(filenr) + ".ap.bin")[0] #path for checking the channel depth
                allchanneldepths = np.hstack( [int( utilities.get_channel_depth(CHANNEL,path) ) for CHANNEL in range(settings['Nchannels']) ] )
                    
                for CHANNEL in range(settings['Nchannels']):
                    if int(utilities.get_channel_depth(CHANNEL,path)) in params['channames_'+subregion]:
                        findchannel = np.flatnonzero(np.vstack(tt_feat_old)[:,0]==CHANNEL)
                        tt_time.append( np.vstack(tt_time_old)[findchannel] )
                        tt_feat.append( np.vstack(tt_feat_old)[findchannel] )
                        tt_pos.append( np.vstack(tt_pos_old)[findchannel] )
                    else:
                        tt_time.append( np.empty((0,1)) )
                        tt_feat.append( np.empty((0,5)) )
                        tt_pos.append( np.empty((0,1)) )
            
            elif subregion_specific == False:
                #load the previously save spike features
                with open(save_folder+"/Decoding_data_"+region+".pkl", "rb") as file:
                    Decoding_data= pickle.load(file)
                tt_time = Decoding_data["event_time"]
                tt_feat = Decoding_data["event_data"]
                tt_pos = Decoding_data["event_pos"]

        elif Extract_features==True: #or extract the spike features now (very time-consuming)
            tt_time = []
            tt_feat = []
            tt_pos = []      
    
            for CHANNEL in range(settings['Nchannels']):
                #add the timestamps and the features per channel
                timestamps= [np.empty((0,1))]
                features= [np.empty((0,5))]
                positions= [np.empty((0,1))]  
    
                for TRIAL in range(len(trials)):
    
                    timerange = ta[sessionnumbers[TRIAL]].time_map("npx", [trials.start[TRIAL], trials.stop[TRIAL]],interpolate_gap=True)  # time range in neuropixels time
                    timerange = timerange + glx_recordingtimes[sessionnumbers[TRIAL]]
    
                    epoch_data = glx_data.get_data(channel_index=CHANNEL, time_range=timerange) #this is what causes the code to be slow
                    if len(np.hstack(epoch_data))==0:
                        if CHANNEL==0:
                            print('Missing data trial '+str(TRIAL))
                    else:
                        
                        filtered = fklabfilter.apply_filter(epoch_data, [300,6000], fs=fs_glx)
                        filtered = np.hstack(filtered)
    
                        # get the spike time = neuralynx time plus the starting timestamp (because behavior_time and the accociated pos_interpolater also have the starting timestamp)
                        epoch_time = np.arange(0, len(filtered)) / fs_glx + trials.start[TRIAL]
                        # get the threshold crossings
                        tc = fklab.segments.Segment.fromlogical(filtered < settings['amp_threshold']*-1 )
    
                        for SPIKE in range(len(tc)):
                            localmin = np.argmin(filtered[tc.start[SPIKE]:tc.stop[SPIKE]+1]) + tc.start[SPIKE] #add the start time to get the index with respect to the whole filtered variable (instead of just this segment)
                            if localmin>=10 and localmin<=len(filtered)-10: #local min has to fit within the boundaries of filtered (at least 10 datapoints before and after)
                                steepestslope = np.min(np.diff(filtered[localmin-10:localmin])/np.diff(np.arange(10)))
                                positive_peak = np.max(filtered[localmin:localmin+10])
                                distancetopeak= np.argmax(filtered[localmin:localmin+10])
    
                                features.append( np.hstack(( CHANNEL,filtered[localmin],steepestslope,positive_peak,distancetopeak )) )
                                timestamps.append( epoch_time[localmin] )
    
                #at the end of all trials for this channel, add all the features and timestamps to the lists
                #!important! Add the timestamps even if they are empty, so that the model is always built with N=384 likelihoods (then it's transferrable to other datasets as well such as ITI and sleep data)
                tt_time.append( np.vstack(timestamps) )
                tt_feat.append( np.vstack(features) )
                appendpositions = np.vstack([pos_interpolator(t)[:, None] for t in tt_time[-1]]) if len(tt_time[-1]) > 0 else np.vstack(positions)
                tt_pos.append( appendpositions )
    
                print("Channel " + str(CHANNEL) + " done")

            # Save the extracted features for later use
            dictionary_data = {"event_time": tt_time,
                               "event_data": tt_feat,
                               "event_pos": tt_pos,
                               "feature_names": settings['feature_names'] }
    
            with open(save_folder+"Decoding_data_"+region+".pkl", "wb") as Decoding_data:
                pickle.dump(dictionary_data, Decoding_data)
                
        # use the factory function to create our data building function for the data
        feature_selection = np.array( [ bool(feature) for feature in settings['feature_selection']] )
        build_data = utilities.data_build_factory(
            decode_bin=settings['decode_bin'],
            event_time=tt_time, 
            event_data=[xx[:,feature_selection] for xx in tt_feat] )
        
        """ Set up decoding """
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)
              
        # get the run epochs
        Scalingfactorpath = plusmaze['maze']['shapes']['track']['shape'].pathlength/(settings['armlength']*settings['narms'])
        run_epochs = fklab.segments.Segment.fromlogical(abs(behavior_velocity)/Scalingfactorpath > settings['speed_threshold'],behavior_time)

        #% load the constructed maze with equal arm lengths
        with open(folder + "processed/graph_maze.yaml", "r") as file: 
              maze = yaml.unsafe_load(file)  
        
        grid_vector=np.arange(0,settings['armlength']*settings['narms'], settings['grid_resolution'])
        
        if Create_decoder == False:
            #load a previously saved decoder
            if len(Load_other_decoder)==0: #load the decoder of this session
                tempdate = date
            elif Load_other_decoder[0]=='N-1': #load the decoder of the previous decoding session
                tempdate = params['Decodingdates_'+region][SESSION-1]
            else:
                tempdate = Load_other_decoder[0]

            decoderloc = glob(params["topfolder"]+"/"+tempdate+"/processed/Decoder_"+region+".hdf5")[0]
            decoder = fklab.decode.Decoder.load_from_hdf5(decoderloc)

        elif Create_decoder == True: #Create the decoder now

            # construct fine grid for complete track and compute squared distance matrix
            fine_grid = np.arange(0, maze.pathlength, settings['fine_grid_resolution'])
            fine_gridx, fine_gridy = np.meshgrid(fine_grid, fine_grid)
            distances = maze.distance(fine_gridx, fine_gridy)**2
            #% construct an encoded space for the subject's position with default kernel bandwidth
            # using the precomputed squared distance matrix
            space = fklab.decode.EncodedSpace("position", distances=distances, bandwidth=settings['pos_bw'])
            
            # construct a coarse grid for evaluation by skipping N points in the fine grid
            grid = space.grid(int(round(settings['grid_resolution'] / settings['fine_grid_resolution'])))
            grid_vector = grid.points()
            
            # construct multi-dimensional euclidean space for spike amplitudes with default kernel bandwidth
            feat_bw = np.array( settings['feat_bw'] )
            spike_space = fklab.decode.EuclideanSpace( ["amp{0}".format(x) for x in range(len(feat_bw[feature_selection]))],bandwidth=feat_bw[feature_selection])
            
            # use the factory function to create our decoder building function for our data
            build_decoder = utilities.decoder_build_factory(   # change for decoder_build_factory_1likelihood if you want the 1likelihood version
                stimulus_space=space,
                grid=grid,
                stimulus_duration=1.0 / settings['stim_sampling_frequency'],
                compression=settings['compression'],
                stimulus=pos, 
                stimulus_time=behavior_time,
            
                event_time=tt_time,
                event_data=[xx[:,feature_selection] for xx in tt_feat],
                event_stimulus=tt_pos,
                event_space=spike_space)
                       
            """ Save the decoder for later use"""
            decoder = build_decoder( run_epochs[:] )
            decodername = folder+"processed/Decoder_"+subregion+".hdf5" if subregion_specific else folder+"processed/Decoder_"+region+".hdf5" 
            decoder.save_to_hdf5(decodername)
            
        if Perform_crossvalidation==True:

            # Perform cross-validation    
            reals = []
            estimates = []
            errors = []
            
            for test_trial in range(len(trials)):
            
                # set training epochs to all trials except the test trial
                training_epochs = run_epochs.intersection(trials[[trial for trial in range(len(trials)) if trial != test_trial]])
                if len(Load_other_decoder)==0: # when loading the decoder of this session
                    decoder = build_decoder(training_epochs) # construct decoder for current training epochs
                #if you're loading a decoder from another session, it is not necessary to redo it for every trial
                
                test_epochs = run_epochs.intersection(trials[test_trial]) # test data during run maze arm runs for test trial only
                decode_segments, data = build_data(test_epochs) # extract event data for each time bin
            
                # perform decoding and concatenate posteriors
                posterior = [decoder.decode(x, settings['decode_bin'], True) for x in data ]
                if len(posterior)>0:
                    posterior = np.vstack(posterior)

                    estimates.append(grid_vector[np.argmax(posterior, axis=1)]) # compute MAP estimates
                    reals.append(linear_pos_interpolator(decode_segments.center)) # determine real stimulus values
                    errors.append( abs(maze.distance(estimates[-1].ravel(), reals[-1].ravel() )) ) # compute errors
            
            estimates = np.concatenate(estimates)
            reals = np.concatenate(reals)
            trial_median_errors = np.array([np.nanmedian(xx) for xx in errors])
            errors = np.concatenate(errors)
            
            # Plot decoding results
            nodelengths = np.zeros(int(settings['narms'] + 1))
            nodelengths[1:] = settings['armlength']
            nodes = np.cumsum(nodelengths)
            nsections = len(nodes) - 1
            
            estimated_section = np.digitize(estimates, nodes) - 1
            real_section = np.digitize(reals, nodes) - 1
            
            # compute error statistics
            median_error = np.nanmedian(errors)  # changed to nanmedian
            correct = 100.0 * np.mean(estimated_section.ravel() == real_section.ravel())
            
            # compute error statistics per maze section
            median_error_by_section = [np.median(errors[np.logical_and(reals >= nodes[k], reals < nodes[k + 1])]) for k in range(nsections)]
            correct_by_section = [100.0 * np.mean(estimated_section[real_section == k] == k) for k in range(nsections)]
            
            # plot confusion matrix: true position vs estimated position
            fig, ax = plt.subplots(1, 2, figsize=(12, 6))
            ax[0].plot(reals, estimates, "ko", alpha=0.3, markersize=4, markeredgecolor="none")
            ax[0].set_ylabel("estimated position on track [linearized cm]")
            ax[0].set_xlabel("real position on track [linearized cm]")
            ax[0].set_title("Confusion plot, " + animal + ", " + region + ", " + date)
            ax[0].set_xticks(nodes)
            ax[0].set_yticks(nodes)
            # plot maze section borders
            for val in nodes:
                ax[0].axhline(val, color="thistle")
                ax[0].axvline(val, color="thistle")
            
            x, y = utilities.ecdf(errors)
            
            ax[1].plot(x, y, "k")
            ax[1].set_ylabel("cumulative density")
            ax[1].set_xlabel("error [cm]")
            ax[1].set_title("Error distribution")
            ax[1].plot(median_error, 0.5, "ko")
            ax[1].text(median_error + 10, 0.5, "median error = {0:0.1f}cm".format(median_error))
            plt.show()
            
            # print summary statistics
            #print("Results "+animal + ", " + region + ", " + date+":")
            #print("overall median error is {0:0.1f}cm".format(median_error))
            #print("median error per maze section is "+ ", ".join(["{0:0.1f}cm".format(x) for x in median_error_by_section]) )    
            #print("overall % correct maze section is {0:0.0f}%".format(correct))
            #print("% correct per maze section is "+ ", ".join(["{0:0.0f}%".format(x) for x in correct_by_section]) )
            
            print(str(round(median_error,1)))
        
        #print(str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')
    #print(animal+' done')

#%% Plot example decoded ripples from one session awake, ITI and sleep to see if the decoder works

animal='Collin'
SESSION=0
RIPPLE=0
params = utilities.get_parameters(animal)
indextypes = ['awake','ITI','sleep']
bypass_builddata = True #whether or not to bypass the build data function (as a proof of principle to check that the results are the same)

for indextype in indextypes:

    # Get the right folders
    date = params['Decodingdates_'+region][SESSION]
    session_number = int(np.flatnonzero(np.hstack(params["Alldates"])==date))
    folders, folder = utilities.concatenate_sessions(session_number, params)
    save_folder = folder+"processed/"+indextype+"/"  

    #Load the extracted features and associated timestamps (of the current indextype - awake,ITI or sleep)
    with open(save_folder+"/Decoding_data_"+region+".pkl", "rb") as file:
        Decoding_data= pickle.load(file)
    tt_time = Decoding_data["event_time"]
    tt_feat = Decoding_data["event_data"]
        
    #load the decoder (this is the decoder built from awake data, which should be used also for ITI and sleep)
    decoderloc = folder+"processed/Decoder_"+region+".hdf5"
    decoder = fklab.decode.Decoder.load_from_hdf5(decoderloc)

    if bypass_builddata==False:
        # use the factory function to create our data building function for the data
        feature_selection = np.array( [ bool(feature) for feature in settings['feature_selection']] )
        build_data = utilities.data_build_factory(
            decode_bin=settings['decode_bin_replay'], #use double the bin size?
            event_time=tt_time,   #these are the spike times from this indextype (e.g. ITI)
            event_data=[xx[:,feature_selection] for xx in tt_feat] ) #these are the spike features from this indextype (e.g. ITI)
            
    #load ripples (= from current indextype)
    with h5py.File(save_folder+'ripple_segments.hdf5', 'r') as h5f: 
        test_epochs = fklab.segments.Segment( h5f['ripple_segments'][:] )
    ripple_segments = test_epochs[np.flatnonzero( test_epochs.duration>0.1 )] #only select long duration ripples

    """ decode activity during selected ripple """
    test_epoch = fklab.segments.Segment( np.hstack(( ripple_segments[RIPPLE].start, ripple_segments[RIPPLE].start+0.200 )) )
    
    if bypass_builddata==False:
        decode_segments, data = build_data( test_epoch ) 
    else:
        #bypass the build_data function
        decode_segments = np.arange(test_epoch.start[0],test_epoch.stop[0],settings['decode_bin_replay'])
        decode_segments = fklab.segments.Segment( np.hstack(( np.vstack(decode_segments[0:-1]),np.vstack(decode_segments[1:]) )) )
        data=[[] for BIN in range(len(decode_segments)) ]
        for BIN in range(len(decode_segments)):
            for N in range(len(tt_time)):
                findtime = np.flatnonzero( decode_segments[BIN].contains(tt_time[N])[0] )
                data[BIN].append( tt_feat[N][findtime] )

    # perform decoding and concatenate posteriors
    posterior = [ decoder.decode( x, settings['decode_bin_replay'], normalize=True ) for x in data ]
    posterior = np.vstack(posterior) 
    time_vector = decode_segments.center - decode_segments[0].start
    timebins = np.asarray(decode_segments) - decode_segments[0].start 

    """ plot the replay event   """ 
    plt.figure(dpi=400)
    plt.imshow( posterior.T, extent = [timebins[0,0], timebins[-1,1],0,len(grid_vector)],
                            aspect='auto', interpolation='none', origin='lower',cmap='Greys',vmax=0.3)
    plt.ylabel('postition (linearized cm)')
    plt.xlabel('time (s)')
    plt.xlim( timebins[0,0],timebins[-1,1] )
    plt.yticks([0,60,120,180,240])
    plt.title('Ripple '+str(RIPPLE)+" "+indextype)
    plt.colorbar(label='Probability')
    plt.show()
                          