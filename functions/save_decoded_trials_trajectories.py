# import libraries:
import numpy as np
import h5py 
import fklab.utilities.yaml as yaml #import tools to parse YAML
import fklab.geometry.shapes # to recognize YAML representations of shapes
import fklab.segments # import utilities to wpork with time segments
import pandas as pd
from glob import glob
from pathlib import Path
import functions.utilities as utilities
import fklab.replay
import pickle
import fklab.decode_tools as decode_tools
from compressed_kde.decode import Decoder

import warnings
warnings.filterwarnings("ignore")

#%%
animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
region = "PFC" #PFC or HC
settings = utilities.get_decodingsettings(region)

indextype = "awake" #"awake","ITI", or "sleep"

decode_bin = 0.05 #settings['decode_bin'] #decode bin: 0.1 - use 0.2 instead?

#%%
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
        decodername = folder+"processed/trajectory_decoder_"+region+".hdf5" 
        decoder = Decoder.load_from_hdf5(decodername)

        #use the original trial times (without extended period on the reward platforms
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
        
        # use the factory function to create our data building function for the data
        feature_selection = np.array( [ bool(feature) for feature in settings['feature_selection']] )

        #load the behavioral data
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
        
        with h5py.File(folder + "processed/linear_pos.hdf5", "r") as file:
            linear_pos = file['linear_pos'][:]
        linear_pos[np.flatnonzero(linear_pos>=120)] -= 120 #
        
        pathlength = settings['armlength']*2 #only decode one path (2 arms)
        grid_vector=np.arange(0,pathlength, settings['grid_resolution'])
            
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)    
        Areas = utilities.get_areas(plusmaze,xypos)
        
        #get the trial category for each trial:
        #0 = W - S (arm 1 to arm 2)
        #1 = E - S (arm 3 to arm 2)
        #2 = E - N (arm 3 to arm 4)
        #3 = W - N (arm 1 to arm 4)
        armcats = [np.nan] * len(trialtimes)
        cat=np.hstack( [np.nan]*len(behavior_time) ) #make the vector of categorial space

        for TRIAL in range(len(trialtimes)):
            starttime=trialtimes['Begin_s'][TRIAL]+trialtimes['NLX_offset'][TRIAL]
            endtime= trialtimes['End_s'][TRIAL]+trialtimes['NLX_offset'][TRIAL]
            startrow = np.argmin(abs(behavior_time-starttime))
            endrow = np.argmin(abs(behavior_time-endtime))
            
            tempareas = np.hstack(Areas[np.intersect1d(np.arange(startrow,endrow),np.argwhere(Areas.astype(str)!='nan'))] )
            armnumbers = [tempareas[s][-1] for s in range(len(tempareas)) if tempareas[s][-1].isdigit()]
            armnumbers = [ int(armnumbers[0]), int(armnumbers[-1]) ] #save the first and the last armnumber (startarm and goal arm), -1 to make the index start from 0
            
            if armnumbers[0]==1 and armnumbers[1]==2:
                armcats[TRIAL]=0
            elif armnumbers[0]==3 and armnumbers[1]==2:
                armcats[TRIAL]=1
            elif armnumbers[0]==3 and armnumbers[1]==4:
                armcats[TRIAL]=2
            elif armnumbers[0]==1 and armnumbers[1]==4:
                armcats[TRIAL]=3
            cat[startrow:endrow] = armcats[TRIAL]
            
        """decode the activity of each full trial"""
        posteriors = []
        posterior_timebins = []
        decoded_positions = []
        decoded_trajectories = []
        
        real_positions = []
        real_trajectories = []
        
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
            
            # find the decoded trajectory
            n, shape = posterior.shape[0], posterior.shape[1:]
            max_posterior = np.unravel_index( np.argmax(posterior.reshape((n, -1)), axis=1), shape )
            max_posterior = np.column_stack(max_posterior)
            
            decoded_positions.append(grid_vector[max_posterior[:, 0]])
            decoded_trajectories.append(max_posterior[:, 1])
            
            #for each time bin of the decoded segments, find the real linearized position on the maze
            closestbins = [ np.argmin(abs(decode_segments.center[BIN]-behavior_time)) for BIN in range(len(decode_segments)) ]
            real_positions.append( linear_pos[closestbins] )
            real_trajectories.append( cat[closestbins] )
            
        # Save the decoded trials
        dictionary_data = {"posteriors": posteriors,
                           "posterior_timebins": posterior_timebins,
                           "decoded_positions": decoded_positions,
                           "real_positions": real_positions,
                           "decoded_trajectories": decoded_trajectories,
                           "real_trajectories": real_trajectories}

        with open(save_folder_region+"trajectory_decoded_trials.pkl", "wb") as Decoding_data:
            pickle.dump(dictionary_data, Decoding_data)   

            
        print('Session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      
    print(animal+' done') 