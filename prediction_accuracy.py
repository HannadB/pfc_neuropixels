#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  7 10:42:16 2023

@author: hanna
"""

# import libraries:
import numpy as np
import functions.utilities as utilities
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import fklab.segments 
from glob import glob
import h5py
import fklab.utilities.yaml as yaml
import fklab.geometry.shapes
#from pathlib import Path
import scipy.stats as scistats

import warnings
warnings.filterwarnings("ignore")

#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

region='PFC' #decoding region ('PFC' or 'HC')
settings = utilities.get_decodingsettings(region)

figurefolder = 'figures/'
savefigs = True
figurenumber = '4' if region=='PFC' else 'S4'
#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

indextype = 'awake'
grid_vector=np.arange(0,settings['armlength']*settings['narms'],settings['grid_resolution'])
#differentiate the four different arm positions
old_posterior_segmentation = [ np.flatnonzero(np.hstack(grid_vector)>=190), #arm 4
                          np.intersect1d(np.flatnonzero(np.hstack(grid_vector)>=70),np.flatnonzero(np.hstack(grid_vector)<120) ), #arm 2
                          np.intersect1d(np.flatnonzero(np.hstack(grid_vector)>=120),np.flatnonzero(np.hstack(grid_vector)<170) ), #arm 3
                          np.flatnonzero(np.hstack(grid_vector)<50) ] #arm 1
centersegment = np.hstack(( np.intersect1d( np.flatnonzero(np.hstack(grid_vector)>=50), np.flatnonzero(np.hstack(grid_vector)<70) ), #between arm 1 and arm 2
                 np.intersect1d( np.flatnonzero(np.hstack(grid_vector)>=170), np.flatnonzero(np.hstack(grid_vector)<190) ) )) #between arm 3 and arm 4

posterior_segmentation = [old_posterior_segmentation[0], #arm 4
                          old_posterior_segmentation[1], #arm 2
                          centersegment, #center
                          old_posterior_segmentation[2], #arm 3
                          old_posterior_segmentation[3],] #arm 1
armnames = [4,2,3,1]

arm_segments = fklab.segments.Segment( np.vstack((  [190,240], #arm 4
                                                    [70,120], #arm 2
                                                    [50,70], #center
                                                    [170,190], #center
                                                    [120,170], #arm 3
                                                    [0,50])) ) #arm 1
arm_segments_index = [0,1,2,2,3,4]

narms = len(posterior_segmentation)
goalarms =[0,1] #only look at the two end arms (index 0 and 1 in this configuration)

performance = ['all','correct','incorrect']
learning=['all','notlearnt','learnt']
rules = ['all','Allo','Cue']

kernels = ['full','start','arm','center']
decode_bin=0.05

#%% Plot example

animal = "Ignacio" #pick an animal

# Load and plot the decoded trials
params = utilities.get_parameters(animal)
# for SESSION in range(len(params['Decodingdates_'+region])):
    
SESSION = 7 #pick a session
trialindex = [15,22] #np.arange(50) #[24] #[15,22] #[24,39,42]
#choose which extra things to plot
plotspiking = False
plotthetaphase = False
plotSWRs = False
plotHCdecoding = False
plotpredictionsegments = True
plotfeedbacksound = False
plotkernel = True
k='start' #choose the time of kernel for summing

# Load and plot the decoded trials
params = utilities.get_parameters(animal)

# Get the right folders
date = params['Decodingdates_'+region][SESSION]
session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
folders, folder = utilities.concatenate_sessions(session_number, params)
save_folder = folder+"processed/"+indextype+"/"

if region=='PFC':
    save_folder_region=save_folder
else: #save the HC results in a separate folder so the results don't get overwritten
    save_folder_region = folder+"processed/"+indextype+"/"+region+"/"

"""load decoded trials"""
#load the previously save spike features
with open(save_folder_region+"decoded_trials.pkl", "rb") as file:
    Decoding_data= pickle.load(file)
posteriors = Decoding_data["posteriors"]
posterior_timebins = Decoding_data["posterior_timebins"]
real_positions = Decoding_data["real_positions"]

trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])

""" plot spike sorting results"""
if plotspiking:
    #also plot the spiking activity of sorted clusters
    filenr,fs_glx,glx_recordingtimes = utilities.get_glx_info(params,region,folders)
    trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
    
    #% Load the spikesorting results
    spikesortingfolder = folder + "/processed/spikesorting" + region
    spikeclusters = np.load(spikesortingfolder + "/spike_clusters.npy")
    spikesamples = np.load(spikesortingfolder + "/spike_times.npy")
    clusterids = pd.read_csv(spikesortingfolder + "/cluster_info.tsv", delim_whitespace=True)
    
    selectioncriteria = np.hstack(np.flatnonzero(clusterids["group"].values == "good"))
    clusterselection = np.array(clusterids["id"][selectioncriteria])
    selectionindex = [np.argwhere(spikeclusters == clusterselection[cc]) for cc in range(len(clusterselection))]
    clusterdepths = np.array(clusterids["depth"][selectioncriteria])
    clusterchannels = np.array(clusterids["ch"][selectioncriteria])
    
    Tspiketimescluster = [ np.hstack(spikesamples[selectionindex[CLUSTER]]) / fs_glx for CLUSTER in range(len(clusterselection)) ]

""" plot SWR on and offset times """
if plotSWRs or (plotkernel and k=='SWR' or k=='nonSWR'):
    #load trials
    with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
        trials=fklab.segments.Segment(h5f['trials'][:])
    with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
        ripple_segments = fklab.segments.Segment( h5f['ripple_segments'][:] )

""" plot theta phase """
if plotthetaphase:
    #get the session number for each theta epoch (= just zeros for non-concatenated sessions)
    sessionnumbers = np.hstack(trialtimes["Session"]) if "Session" in trialtimes.keys() else np.zeros(len(trialtimes)).astype(int) #for concatenated sessions
    with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
        trials=fklab.segments.Segment(h5f['trials'][:])
    sessionnr = int( np.flatnonzero(np.hstack(params['Alldates'])==date) )
    #then get the theta phase per time point for both the PFC LFP and the hippocampal LFP
    PFCtheta_time,PFCtheta_phase = utilities.get_thetaphasepertrial('PFC',params,sessionnr,sessionnumbers,trials) 
    if 'sn_HC' in params.keys(): #only when there was a hippocampus probe (not for Andy)
        HCtheta_time,HCtheta_phase = utilities.get_thetaphasepertrial('HC',params,sessionnr,sessionnumbers,trials) 
            
""" stuff for the kernels based on position and speed"""
if k=='start' or k=='arm' or k=='center' or k=='lowspeed':
    ## Maze data
    with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
          plusmaze = yaml.unsafe_load(file)
    pixel2cm = plusmaze['maze']['shapes']['track']['shape'].pathlength/(settings['armlength']*settings['narms'])
    ## Behavioral data (localize output)
    positionhdf = "processed/epochs/training/position.hdf5"
    behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
    behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
    xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
    
    xpos = pd.Series(xypos[:,0]).interpolate()
    ypos = pd.Series(xypos[:,1]).interpolate()
    xypos = np.vstack((xpos,ypos)).T
    
    speed = np.hstack([abs(behavior[FOLDER]["velocity"][:])/pixel2cm for FOLDER in range(len(behavior))])
    areas = utilities.get_areas(plusmaze,xypos,size=30)

for TRIAL in trialindex: #
    
    timebins = posterior_timebins[TRIAL].center - posterior_timebins[TRIAL].center[0]
    trialsegment = fklab.segments.Segment( np.hstack((timebins[0],timebins[-1])) )
        
    if timebins[-1]<8: #only plot short trials - easier to see

        totalsubplots = 12 if plotspiking else 10
        fig,ax = plt.subplots(totalsubplots,1,dpi=400,figsize=(10,10))
        gs = fig.add_gridspec(totalsubplots,1)

        for ARMS in range(narms):
        
            posbins = grid_vector[posterior_segmentation[ARMS]]
            segmented_posterior = posteriors[TRIAL][:,posterior_segmentation[ARMS]]
            
            ax[ARMS].imshow( segmented_posterior.T, aspect='auto',cmap='Greys',origin='lower',
                            extent=[timebins[0],timebins[-1],posbins[0],posbins[-1]],vmin=0,vmax=0.8)
            
            summed_posterior = np.sum(segmented_posterior,axis=1)
            ax[ARMS+narms].fill_between(timebins,summed_posterior,color='k',alpha=0.5 )
            
        #plot real position:
        for pos,time in zip(real_positions[TRIAL],timebins):
            if ~np.isnan(pos):
                findarm = np.flatnonzero( np.hstack([ arm_segments[ARM].contains(pos)[0] for ARM in range(len(arm_segments)) ]) )
                ax[arm_segments_index[int(findarm)]].plot( time,pos,'ro',markersize=2,alpha=0.4 )
        
        if plotspiking:
            AX=ARMS
            ax[AX] = fig.add_subplot(gs[ARMS:, 0])
            for CLUSTER in range(len(clusterselection)):
                
                depth = clusterdepths[CLUSTER]
        
                spiketimesclustertrial = np.hstack(Tspiketimescluster[CLUSTER]) - trialtimes['Begin_s'][TRIAL]
                st = spiketimesclustertrial[ np.flatnonzero(trialsegment.contains(spiketimesclustertrial)[0]) ]
                
                for SPIKE in st:
                    y=np.arange(depth,depth+20)
                    x = np.hstack([SPIKE] * 20)
                    ax[AX].plot(x,y,color='k',linewidth=0.5)
                    
            ax[AX].axhspan(params['channames_ACC'][0],params['channames_ACC'][-1],color='pink',alpha=0.2)   
            ax[AX].axhspan(params['channames_PLC'][0],params['channames_PLC'][-1],color='green',alpha=0.2)   
            ax[AX].axhspan(params['channames_ILC'][0],params['channames_ILC'][-1],color='blue',alpha=0.2) 
        
        #set the axes off for all subplots
        for AX in range(totalsubplots):
            ax[AX].xaxis.set_visible(False)
            ax[AX].yaxis.set_visible(False)
            ax[AX].set_xlim(timebins[0],timebins[-1])
        #only show the x axis for the bottom one
        ax[AX].xaxis.set_visible(True)
        ax[AX].set_xlabel('Time (s)')
        
        #remove the box around the 4 plots with the added posteriors
        for AX in range(narms,narms*2):    
            ax[AX].spines['top'].set_visible(False)
            ax[AX].spines['right'].set_visible(False)
            ax[AX].spines['bottom'].set_visible(False)
            ax[AX].spines['left'].set_visible(False)
            
        
        #add the hippocampal decoded activity as well
        if plotHCdecoding and date in params['Decodingdates_HC']:
            
            save_folder_region = folder+"processed/"+indextype+"/HC/"
            
            """load decoded trials"""
            #load the previously save spike features
            with open(save_folder_region+"decoded_trials.pkl", "rb") as file:
                Decoding_data= pickle.load(file)
            HCposteriors = Decoding_data["posteriors"]
            HCposterior_timebins = Decoding_data["posterior_timebins"]
            HCreal_positions = Decoding_data["real_positions"]
            
            for ARMS in range(narms):
            
                posbins = grid_vector[posterior_segmentation[ARMS]]
                segmented_posterior = HCposteriors[TRIAL][:,posterior_segmentation[ARMS]]
                
                summed_posterior = np.sum(segmented_posterior,axis=1)
                ax[ARMS+narms].fill_between(timebins,summed_posterior,color='b',alpha=0.5 )
        
        # #plot SWRs as yellow shaded areas
        if plotSWRs:
            rippleindex = np.flatnonzero(trials[TRIAL].contains(ripple_segments.center)[0])
            for SWR in rippleindex:
                for AX in range(totalsubplots):
                    ax[AX].axvspan( ripple_segments.start[SWR]-trials.start[TRIAL],
                                    ripple_segments.stop[SWR]-trials.start[TRIAL],color='yellow',alpha=0.2 )
            
        #plot theta phase
        if plotthetaphase:
            thetatrial = (PFCtheta_phase[TRIAL]+10) / (np.pi +10)
            for ARMS in range(narms):
    
                ax[ARMS+narms].plot(PFCtheta_time[TRIAL]-trials[TRIAL].start,thetatrial,color='k',alpha=1 )       
        
        #plot kernel for summing the probabilities
        if plotkernel:
            
            segmented_posterior = [ posteriors[TRIAL][:,posterior_segmentation[ARM]] for ARM in range(narms) ]
            
            #get arms of the real position
            findarms = np.hstack([np.nan] * len(real_positions[TRIAL]))
            for POS in range(len(real_positions[TRIAL])):
                pos=real_positions[TRIAL][POS]
                if ~np.isnan(pos):
                    findarms[POS] = arm_segments_index[  int(np.flatnonzero( [ arm_segments[ARM].contains(pos)[0][0] for ARM in range(len(arm_segments)) ] )) ]
                
            endarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[-1]])
            endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm
            
            if k=='SWR' or k=='nonSWR':
                """stuff for the SWR kernel"""
                rippleindex = np.flatnonzero(trials[TRIAL].contains(ripple_segments.center)[0])
                trialripples = ripple_segments.center[rippleindex] - trials[TRIAL].start
                timebins_segments = fklab.segments.Segment( np.vstack((timebins[0:endarmindex],timebins[1:endarmindex+1])).T )
                ripples_per_bin = [len(np.flatnonzero(timebins_segments[SEG].contains(trialripples)[0])) for SEG in range(len(timebins_segments)) ]
            
            """ stuff for the kernels based on position and speed"""
            if k=='start' or k=='arm' or k=='center' or k=='lowspeed':
                speedtrial=[]
                areastrial=[]
                for BIN in posterior_timebins[TRIAL].center:
                    closesttime = np.argmin( abs(behavior_time-BIN) )
                    speedtrial.append( speed[closesttime] )
                    areastrial.append( areas[closesttime] )
                
                kernel = utilities.gkern(kernlen=endarmindex, output=k,
                                          speed=np.hstack(speedtrial[0:endarmindex]),
                                          mazeareas=np.hstack(areastrial[0:endarmindex])) #segpos=[segmented_posterior[0],segmented_posterior[1]])
            else:
                kernel = utilities.gkern(kernlen=endarmindex, output=k,
                                          mazeareas = findarms,
                                          segpos=[segmented_posterior[0],segmented_posterior[1]])
                
            if len(kernel)==0:
                continue
            
            startk = utilities.gkern(kernlen=endarmindex, output='start',
                                    speed=np.hstack(speedtrial[0:endarmindex]),
                                    mazeareas=np.hstack(areastrial[0:endarmindex]))
            centerk = utilities.gkern(kernlen=endarmindex, output='center',
                                    speed=np.hstack(speedtrial[0:endarmindex]),
                                    mazeareas=np.hstack(areastrial[0:endarmindex]))
            for ARMS in range(totalsubplots): #temparms: #
                platformindex = np.flatnonzero(startk[0]==1)[-1]
                #ax[ARMS+4].fill_between(timebins[0:endarmindex],kernel[ARMS],color='r',alpha=0.1 )
                #ax[ARMS].axvline(timebins[0],color='r',linestyle='--',alpha=0.8 )
                #ax[ARMS].axvline(timebins[platformindex],color='r',linestyle='--',alpha=0.8 )
                #ax[ARMS].axvline(timebins[np.flatnonzero(centerk[0]==1)[0]],color='r',linestyle='--',alpha=0.8 )
                ax[ARMS].axvline(timebins[endarmindex],color='r',linestyle='--',alpha=0.8 )

        if plotpredictionsegments:
            
            #get arms of the real position
            findarms = np.hstack([np.nan] * len(real_positions[TRIAL]))
            for POS in range(len(real_positions[TRIAL])):
                pos=real_positions[TRIAL][POS]
                if ~np.isnan(pos):
                    findarms[POS] = arm_segments_index[  int(np.flatnonzero( [ arm_segments[ARM].contains(pos)[0][0] for ARM in range(len(arm_segments)) ] )) ]
                
            endarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[-1]])
            endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm

            for ARMS in goalarms:
                
                color='peru' if ARMS==endarm else 'saddlebrown'
                
                posbins = grid_vector[posterior_segmentation[ARMS]]
                segmented_posterior = posteriors[TRIAL][:,posterior_segmentation[ARMS]]
                summed_posterior = np.sum(segmented_posterior,axis=1)[0:endarmindex] #
                
                prediction_segments = fklab.segments.Segment.fromlogical( summed_posterior>0.5,timebins[0:endarmindex] ) #endarmindex
                prediction_segments = prediction_segments.join(gap=0.05)
                for SEG in range(len(prediction_segments)):                   
                    ax[ARMS].axvspan( prediction_segments.start[SEG],prediction_segments.stop[SEG],color=color,alpha=0.5)
        
        if plotfeedbacksound:
            
            color = 'green' if trialtimes['Response'][TRIAL]=="C" else 'red'
            feedbacktime = trialtimes['Eventtimes'][TRIAL] - trialtimes['Begin_s'][TRIAL]
            for ARMS in range(totalsubplots):
                ax[ARMS].axvline( feedbacktime, color=color,linestyle='--')
                
        plt.suptitle(animal+' session: '+str(SESSION)+', trial: '+str(TRIAL))
        plt.show()
        
#%% Predict choice based on non-local representations

""" can we predict which direction the animal will turn based on the non-local representations
on the start arm? 

"""

RECALCULATE=False #whether to calculate from scratch (time consuming)
SAVE=False #save the results to the 'preprocessed' folder
LOAD=True #load the previously saved results from the 'preprocessed' folder

if RECALCULATE: 
    

    for p in performance:
        for l in learning:
            for r in rules:
                for k in kernels:
                    vars()[p+'_'+l+'_'+k+'_'+r] = []
                    vars()['shuffle'+p+'_'+l+'_'+k+'_'+r] = []
    
    for animal in animals:
    
        params = utilities.get_parameters(animal)
        
        for SESSION in range(len(params['Decodingdates_'+region])):
            
            for p in performance:
                for l in learning:
                    for r in rules:
                        for k in kernels:
                            vars()['session'+p+'_'+l+'_'+k+'_'+r] = []
                            vars()['sessionshuffle'+p+'_'+l+'_'+k+'_'+r] = []
            # Get the right folders
            date = params['Decodingdates_'+region][SESSION]
            session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
            folders, folder = utilities.concatenate_sessions(session_number, params)
            save_folder = folder+"processed/"+indextype+"/"
            
            if region=='PFC':
                save_folder_region=save_folder
            else: #save the HC results in a separate folder so the results don't get overwritten
                save_folder_region = folder+"processed/"+indextype+"/"+region+"/"
            
            """load decoded trials"""
            #load the previously save spike features
            with open(save_folder_region+"decoded_trials.pkl", "rb") as file:
                Decoding_data= pickle.load(file)
            posteriors = Decoding_data["posteriors"]
            posterior_timebins = Decoding_data["posterior_timebins"]
            real_positions = Decoding_data["real_positions"]
            
            trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
                    
            """ stuff for the kernels based on position and speed"""
            ## Maze data
            with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
                  plusmaze = yaml.unsafe_load(file)
            ## Behavioral data (localize output)
            positionhdf = "processed/epochs/training/position.hdf5"
            behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
            behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
            xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
    
            areas = utilities.get_areas(plusmaze,xypos,size=30)
        
            for TRIAL in range(len(posteriors)):
                
                #get trial characteristics
                ptrial = ['all'] #performance
                ltrial = ['all'] #learning
                rtrial = ['all'] #rule
                
                if trialtimes['Response'][TRIAL]=='N' or trialtimes['Response'][TRIAL]=='B':
                    continue # skip straight or back trials (no prediction can be made)
                if trialtimes['Response'][TRIAL]=='C':
                    ptrial.append( 'correct' )
                elif trialtimes['Response'][TRIAL]=='I':
                    ptrial.append( 'incorrect' )
    
                if 'Learningcurve' in list(trialtimes.keys()):
                    if 'Early' in str(trialtimes['Learningcurve'][TRIAL]) or 'Middle' in str(trialtimes['Learningcurve'][TRIAL]):
                        ltrial.append( 'notlearnt' )
                    elif 'Stable' in str(trialtimes['Learningcurve'][TRIAL]) or 'Reinst' in str(trialtimes['Learningcurve'][TRIAL]):
                        ltrial.append( 'learnt' )
                
                if 'Rule' in list(trialtimes.keys()):
                    rtrial.append( trialtimes['Rule'][TRIAL][0:str(trialtimes['Rule'][TRIAL]).find('-')] )
    
                #get arms of the real position
                findarms = np.hstack([np.nan] * len(real_positions[TRIAL]))
                for POS in range(len(real_positions[TRIAL])):
                    pos=real_positions[TRIAL][POS]
                    if ~np.isnan(pos):
                        findarms[POS] = arm_segments_index[  int(np.flatnonzero( [ arm_segments[ARM].contains(pos)[0][0] for ARM in range(len(arm_segments)) ] )) ]
                endarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[-1]]) #the last non-nan is the end arm
                endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm
    
                if endarm not in goalarms:
                    print('skipped trial '+str(TRIAL))
                    continue #skip the trial if the last real position was not in one of the two goal arms
    
                """ stuff for the kernels based on position"""
                areastrial=[]
                for BIN in posterior_timebins[TRIAL].center:
                    closesttime = np.argmin( abs(behavior_time-BIN) )
                    areastrial.append( areas[closesttime] )
                    
                for k in kernels:
    
                    kernel = utilities.gkern(kernlen=endarmindex, output=k,
                                             mazeareas=np.hstack(areastrial[0:endarmindex])) #segpos=[segmented_posterior[0],segmented_posterior[1]])
                    
                    if len(kernel)==0 or np.sum(kernel)==0:
                        continue
                    
    
                    predicted = utilities.predicted_direction(posteriors[TRIAL],endarmindex,endarm,kernel,goalarms,
                                                              posterior_segmentation,normalizeto='goalarms')
                        
                    #roll over the position axis (not over time, because the actual end arm is highly represented at the end of the trial)
                    #shuffled_posteriors, _ = fklab.utilities.general.randomize( posteriors[TRIAL], axis=1, method='roll' )
                    
                    endarms = np.hstack(( posterior_segmentation[0],posterior_segmentation[1] ))
                    shuffled_posterior_segmentation = [np.arange(len(posterior_segmentation[0])),
                                                       np.arange(len(posterior_segmentation[1])) +len(posterior_segmentation[0])]
                    shuffled_posteriors = []
                    for TIME in range(posteriors[TRIAL].shape[0]):
                        randomizedendarms,_ = fklab.utilities.general.randomize( endarms,method='shuffle')
                        shuffled_posteriors.append( posteriors[TRIAL][TIME,randomizedendarms] )
    
                    predicted_shuffle = utilities.predicted_direction(np.vstack(shuffled_posteriors),endarmindex,endarm,kernel,goalarms,
                                                              shuffled_posterior_segmentation,normalizeto='goalarms')
                
                    for p in ptrial:
                        for l in ltrial:
                            for r in rtrial:
                                vars()['session'+p+'_'+l+'_'+k+'_'+r].append( predicted )
                                #take the median because the values below and above zero will cancel each other out
                                vars()['sessionshuffle'+p+'_'+l+'_'+k+'_'+r].append( predicted_shuffle )
                                
            #at the end of the session, add the prediction rates for this session  
            for p in performance:
                for l in learning:
                    for r in rules:
                        for k in kernels:
                            tempvars = vars()['session'+p+'_'+l+'_'+k+'_'+r]
                            if len(tempvars)>0: #if this rule was present this session
                                #vars()[l+'_'+k+'_'+r].append(  np.sum(tempvars) / len(tempvars) )
                                vars()[p+'_'+l+'_'+k+'_'+r].append(  np.mean(tempvars) )
                                
                                vars()['shuffle'+p+'_'+l+'_'+k+'_'+r].append(  np.mean(vars()['sessionshuffle'+p+'_'+l+'_'+k+'_'+r]) )
                                
            print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      
    
statsfolder = 'preprocessed/'
filename = statsfolder+"prediction_accuracy.pkl" if region=='PFC' else statsfolder+"HCprediction_accuracy.pkl"

performance = ['all','correct','incorrect']
learning=['all','notlearnt','learnt']
rules = ['all','Allo','Cue']
kernels = ['full','start','arm','center']
    

# save the obtained lists
if SAVE:

    alldict=dict()
    
    for p in performance:
        alldict[p]={}
        for l in learning:
            alldict[p][l]={}
            for r in rules:
                alldict[p][l][r]={}
                for k in kernels:
               
                    alldict[p][l][r][k]={'realdata': vars()[p+'_'+l+'_'+k+'_'+r],
                                         'shuffle': vars()['shuffle'+p+'_'+l+'_'+k+'_'+r] }
    
    with open(filename, "wb") as file:
        pickle.dump(alldict, file)
        
# load the lists that were previously saved
if LOAD:
    
    with open(filename, "rb") as file:
        alldict = pickle.load(file)
    
    for p in performance:
        for l in learning:
            for r in rules:
                for k in kernels:
               
                    vars()[p+'_'+l+'_'+k+'_'+r] = alldict[p][l][r][k]['realdata']
                    vars()['shuffle'+p+'_'+l+'_'+k+'_'+r] = alldict[p][l][r][k]['shuffle']

#%% plot the prediction accuracy per learning type (not learnt / learnt)

p = 'all'
learning = ['notlearnt','learnt']
rules = ['Allo','Cue']
kernels = ['start','arm','center']

for l in learning:
    plt.figure(dpi=400,figsize=(5,5))
    plt.title('Prediction of arm choice '+region+' decoding, rule '+l.lower())
    colors=['Navy','Darkorange']
    offsets = [[-0.3,-0.1],[0.1,0.3]]   
    
    for K in range(len(kernels)):
        
        k=kernels[K]
        #plot shuffled data
        r='all'
        tempvars = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r])   
        scatter = np.linspace(offsets[0][0],offsets[0][1],num=len(tempvars))
        plt.plot(K+scatter,tempvars,color='k',marker='o',linestyle='None',markersize=5,alpha=0.2)
        plt.plot(K+scatter, [np.mean(tempvars)]*len(tempvars),color='k',lw=3)    
        
        for R in range(len(rules)):
            r=rules[R]        
            
            #plot real data
            tempvars = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])   
            scatter = np.linspace(offsets[1][0],offsets[1][1],num=len(tempvars))
            plt.plot(K+scatter,tempvars,color=colors[R],marker='o',linestyle='None',markersize=5,alpha=0.5)
            plt.plot(K+scatter, [np.mean(tempvars)]*len(tempvars),color=colors[R],lw=3,alpha=1)
        
    plt.xticks(np.arange(len(kernels)),kernels)
    plt.axhline(0,color='k',linestyle='--')
    plt.ylim(-1,1.2)
    
#%% plot the prediction accuracy per performance (correct / incorrect)

performance = ['correct','incorrect']
l = 'all'
rules = ['Allo','Cue']
kernels = ['start','arm','center']

for p in performance:
    plt.figure(dpi=400,figsize=(5,5))
    plt.title('Prediction of arm choice '+region+' decoding, '+p+' trials')
    colors=['Navy','Darkorange']
    offsets = [[-0.3,-0.1],[0.1,0.3]]
    
    for K in range(len(kernels)):
        
        k=kernels[K]
        #plot shuffled data
        r='all'
        tempvars = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r])   
        scatter = np.linspace(offsets[0][0],offsets[0][1],num=len(tempvars))
        plt.plot(K+scatter,tempvars,color='k',marker='o',linestyle='None',markersize=5,alpha=0.2)
        plt.plot(K+scatter, [np.mean(tempvars)]*len(tempvars),color='k',lw=3)      
            
        for R in range(len(rules)):
            
            r=rules[R]

            #plot real data
            tempvars = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])   
            scatter = np.linspace(offsets[1][0],offsets[1][1],num=len(tempvars))
            plt.plot(K+scatter,tempvars,color=colors[R],marker='o',linestyle='None',markersize=5,alpha=0.5)
            plt.plot(K+scatter, [np.mean(tempvars)]*len(tempvars),color=colors[R],lw=3,alpha=1)
        
    plt.xticks(np.arange(len(kernels)),kernels)
    plt.axhline(0,color='k',linestyle='--')
    plt.ylim(-1,1.2)

#%% plot the prediction accuracy at the center per learning category

k='center'
p = 'all'
learning = ['notlearnt','learnt']
learninglabels = ['rule not learned','rule learned']
rules = ['Allo','Cue']

plt.figure(dpi=400,figsize=(4.5,5))
plt.title('Prediction of arm choice '+region+' decoding, maze area: '+k)
colors=['Navy','Darkorange']
offsets = [[-0.3,-0.1],[0.1,0.3]]

for L in range(len(learning)):
    
    l = learning[L]
        
    #plot shuffled data
    r='all'
    tempvars = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r])   
    scatter = np.linspace(offsets[0][0],offsets[0][1],num=len(tempvars))
    plt.plot(L+scatter,tempvars,color='k',marker='o',linestyle='None',markersize=5,alpha=0.2)
    plt.plot(L+scatter, [np.mean(tempvars)]*len(tempvars),color='k',lw=3)      
        
    for R in range(len(rules)):
        
        r=rules[R]

        #plot real data
        tempvars = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])   
        scatter = np.linspace(offsets[1][0],offsets[1][1],num=len(tempvars))
        plt.plot(L+scatter,tempvars,color=colors[R],marker='o',linestyle='None',markersize=5,alpha=0.5)
        plt.plot(L+scatter, [np.mean(tempvars)]*len(tempvars),color=colors[R],lw=3,alpha=1)
        
    plt.xticks(np.arange(len(learning)),learninglabels)
    plt.axhline(0,color='k',linestyle='--')
    plt.ylim(-1,1.2)
    
if savefigs:
    plt.savefig(figurefolder+'Fig_'+figurenumber+'b.svg')
plt.show()    

#%% print stats learnt / not learnt

p = 'all'

rules=['all'] #,'Allo','Cue']
learning = ['notlearnt','learnt']
kernels=['center']

for l in learning:
    print('---rule '+l+'---')
    
    for r in rules:
        
        print('rule: '+r)
        
        for k in kernels:
            realdata = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])  
            shuffleddata = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r]) 
            
            M,SEM,teststr = utilities.simplestats([np.concatenate(realdata),np.concatenate(shuffleddata)],statstype='paired')
            print('kernel: '+k+', prediction index: '+M[0]+', '+SEM[0]+'; '+teststr)
        print(' ')
    print(' ')
    
#%% print stats correct / incorrect (supplemental)

l = 'all'

rules=['Allo','Cue']
performance = ['correct','incorrect']

for p in performance:
    print('---'+p+' trials---')
    
    for r in rules:
        
        print('rule: '+r)
        
        for k in kernels:
            realdata = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])  
            shuffleddata = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r]) 

            M,SEM,teststr = utilities.simplestats([np.concatenate(realdata),np.concatenate(shuffleddata)],statstype='paired')
            print('kernel: '+k+', prediction index: '+M[0]+', '+SEM[0]+'; '+teststr)
        print(' ')
    print(' ')
    
#%% print stats correct / incorrect (- do not differentiate rules)

l = 'all'
r='all'

performance = ['correct','incorrect']

for p in performance:
    print('---'+p+' trials---')
    print('rule: '+r)
    
    for k in kernels:
        realdata = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])  
        shuffleddata = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r]) 

        M,SEM,teststr = utilities.simplestats([np.concatenate(realdata),np.concatenate(shuffleddata)],statstype='paired')
        print('kernel: '+k+', prediction index: '+M[0]+', '+SEM[0]+'; '+teststr)
    print(' ')
    
#%% print stats all learning; all performance

l = 'all'
p = 'all'
k = 'center'

rules = ['all','Allo','Cue']
for r in rules:
    realdata = np.vstack(vars()[p+'_'+l+'_'+k+'_'+r])  
    shuffleddata = np.vstack(vars()['shuffle'+p+'_'+l+'_'+k+'_'+r]) 

    M,SEM,teststr = utilities.simplestats([np.concatenate(realdata),np.concatenate(shuffleddata)],statstype='paired')
    print('rule: '+r+', kernel: '+k+', prediction index: '+M[0]+', '+SEM[0]+'; '+teststr)
    print(' ')