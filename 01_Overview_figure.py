#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Oct  6 13:43:50 2021

@author: hanna
"""


# import libraries:
#import os
from glob import glob
from pathlib import Path

#import fklab.decode 
import fklab.geometry.shapes  # to recognize YAML representations of shapes
import fklab.segments  # import utilities to wpork with time segments
import matplotlib.pyplot as plt  # import plotting tools and set up
import numpy as np
import pandas as pd
from fklab.io import spikeGLX
import fklab.signals.filter.filter as fklabfilter
import fklab.signals.ripple as ripple
from functions.utilities import concatenate_sessions,get_parameters,get_glx_info,get_trials
from fklab.signals.time_alignment import TimeAlignment
import h5py
import matplotlib

import functions.utilities as utilities
import pickle

import warnings
warnings.filterwarnings("ignore")

"""
For plotting spikes from all regions under each other

"""

#%% pick one session and plot all spikes 

animal = "Ignacio"  # choose an animal
regions = ["PFC","HC"] #this is for when you want to use both regions

# Get the parameters per animal
params = get_parameters(animal)

SESSION = 12  # pick a session
#for SESSION in range(len(params['Alldates'])): #loop through all sessions

folders, folder = concatenate_sessions(SESSION, params)

# get the trialtimes
trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
#trials = get_trials(trialtimes,folders) #get the right trial times with neuralynx timestamps

with h5py.File(folder + "processed/epochs/training/position.hdf5", "r") as behavior:
    behavior_time = behavior["time"][:] 
    xypos = behavior["position"][:]
    behavior_velocity =behavior["velocity"][:]

TRIAL=0
#for TRIAL in range(ntrials):
plt.figure(dpi=400,figsize=(6,8))
plt.xlabel('Time (s)')
ylength = 50
yspacing = 100
y=np.arange(ylength)
x=np.zeros(len(y))

for region in regions:
    
    filenr,fs_glx,glx_recordingtimes = get_glx_info(params,region,folders)

    #% Load the spikesorting results
    spikesortingfolder = folder + "/processed/spikesorting" + region
    spikeclusters = np.load(spikesortingfolder + "/spike_clusters.npy")
    spikesamples = np.load(spikesortingfolder + "/spike_times.npy")
    spikeamplitudes = np.load(spikesortingfolder + "/amplitudes.npy")
    clusterids = pd.read_csv(spikesortingfolder + "/cluster_info.tsv", delim_whitespace=True)

    selectioncriteria = np.hstack(np.argwhere(clusterids["group"].values == "good"))
    #sort the selectioncriteria per depth
    if region=="HC":
        HCdepths = [3000,5500]    
        selectioncriteria = selectioncriteria[np.intersect1d(
            np.flatnonzero(np.array(clusterids["depth"][selectioncriteria])>=HCdepths[0]),
            np.flatnonzero(np.array(clusterids["depth"][selectioncriteria])<=HCdepths[1])
            )]
    selectioncriteria = selectioncriteria[np.argsort(np.array(clusterids["depth"][selectioncriteria]))]
    
    clusterselection = np.array(clusterids["id"][selectioncriteria])
    selectionindex = [np.argwhere(spikeclusters == clusterselection[cc]) for cc in range(len(clusterselection))]
    clusterdepths = np.array(clusterids["depth"][selectioncriteria])
    clusterchannels = np.array(clusterids["ch"][selectioncriteria])

    for CLUSTER in range(len(clusterselection)):
        spikesamplescluster = np.vstack(spikesamples[selectionindex[CLUSTER]] )  # all the raw spike samples for this cluster (not divided by sampling rate or pulse extracted)
        Tspiketimescluster = ( np.hstack(spikesamplescluster) / fs_glx )  # all spike times in seconds for this cluster
        
        if region=="HC":
            color='k'
        else:
            color='olive' if clusterdepths[CLUSTER]>2500 else 'steelblue'

        spiketimesclustertrial = Tspiketimescluster[ np.intersect1d( np.flatnonzero(Tspiketimescluster>trialtimes['Begin_s'][TRIAL]),
                                                                    np.flatnonzero(Tspiketimescluster<trialtimes['End_s'][TRIAL] + 2) ) ]
        spiketimesclustertrial = spiketimesclustertrial - trialtimes['Begin_s'][TRIAL]
        for SPIKE in spiketimesclustertrial:
            x[:]=SPIKE
            plt.plot(x,y,color=color,linewidth=1)
        y+=yspacing
trialstart = np.flatnonzero(abs(behavior_time-np.asarray(trials)[TRIAL,0])==min(abs(behavior_time-np.asarray(trials)[TRIAL,0])))
trialend= np.flatnonzero(abs(behavior_time-(np.asarray(trials)[TRIAL,1]+2))==min(abs(behavior_time-(np.asarray(trials)[TRIAL,1]+2))))
timerangevel = behavior_time[int(trialstart):int(trialend)] - behavior_time[int(trialstart)]
vel = behavior_velocity[int(trialstart):int(trialend)] 
plt.plot(timerangevel, abs(vel)*(yspacing/5)+y[-1], color='k',linewidth=1)
plt.xlim(15,20)  
plt.yticks( np.arange(0,y[-1],y[-1]/5), np.round(np.arange(0,y[-1],y[-1]/5) / (ylength+yspacing),2) ) 
plt.show()


#%% plot only place cell-like hippocampal units

animal = "Ignacio"  # choose an animal
region = "HC"

# Get the parameters per animal
params = get_parameters(animal)

SESSION = 11  # pick a session
folders, folder = concatenate_sessions(SESSION, params)

# get the trialtimes
trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])

with h5py.File(folder + "processed/epochs/training/position.hdf5", "r") as behavior:
    behavior_time = behavior["time"][:] 
    xypos = behavior["position"][:]
    behavior_velocity =behavior["velocity"][:]

velocity = pd.Series(abs(behavior_velocity)).interpolate().values

with h5py.File(folder + "processed/linear_pos.hdf5", "r") as file:
    linear_pos = file['linear_pos'][:]
            
#TRIAL=0
for TRIAL in range(44,45): #len(trialtimes)):
    #initialize figure
    plt.figure(dpi=400,figsize=(6.75,6))
    plt.xlabel('Time (s)')
    ylength = 50
    yspacing = 100 #how long to make each spike
    size_speedcurve=5 #how much to scale up the size of the speed and position curves
    y=np.arange(ylength)
    x=np.zeros(len(y))
    
    #color map for spikes
    cmap = matplotlib.cm.get_cmap('viridis')
    
        
    filenr,fs_glx,glx_recordingtimes = get_glx_info(params,region,folders)
    
    #% Load the spikesorting results
    spikesortingfolder = folder + "/processed/spikesorting" + region
    spikeclusters = np.load(spikesortingfolder + "/spike_clusters.npy")
    spikesamples = np.load(spikesortingfolder + "/spike_times.npy")
    spikeamplitudes = np.load(spikesortingfolder + "/amplitudes.npy")
    clusterids = pd.read_csv(spikesortingfolder + "/cluster_info.tsv", delim_whitespace=True)
    
    selectioncriteria = np.hstack(np.argwhere(clusterids["group"].values == "good"))
    
    selectioncriteria = selectioncriteria[np.argsort(np.array(clusterids["depth"][selectioncriteria]))]
    
    clusterselection = np.array(clusterids["id"][selectioncriteria])
    selectionindex = [np.argwhere(spikeclusters == clusterselection[cc]) for cc in range(len(clusterselection))]
    clusterdepths = np.array(clusterids["depth"][selectioncriteria])
    clusterchannels = np.array(clusterids["ch"][selectioncriteria])
    
    keepspikes=[]
    medians=[]
    for CLUSTER in range(len(clusterselection)):
        spikesamplescluster = np.vstack(spikesamples[selectionindex[CLUSTER]] )  # all the raw spike samples for this cluster (not divided by sampling rate or pulse extracted)
        Tspiketimescluster = ( np.hstack(spikesamplescluster) / fs_glx )  # all spike times in seconds for this cluster
        
        spiketimesclustertrial = Tspiketimescluster[ np.intersect1d( np.flatnonzero(Tspiketimescluster>trialtimes['Begin_s'][TRIAL]),
                                                                    np.flatnonzero(Tspiketimescluster<trialtimes['End_s'][TRIAL] ) ) ]
        spiketimesclustertrial = spiketimesclustertrial - trialtimes['Begin_s'][TRIAL]
        
        if len(spiketimesclustertrial)>0:
            iqr = np.percentile(spiketimesclustertrial,75)-np.percentile(spiketimesclustertrial,25)
            if iqr<5:
                keepspikes.append(spiketimesclustertrial)
                medians.append(np.median(spiketimesclustertrial))
            
    #plot clusters
    for C,CLUSTER in enumerate(np.argsort(medians)): #sort by median time
        color = cmap(C/len(medians))    
        spiketimesclustertrial = keepspikes[CLUSTER]        
        for SPIKE in spiketimesclustertrial:
            x[:]=SPIKE
            plt.plot(x,y,color=color,linewidth=1)
        y+=yspacing
    
    
    #plot velocity
    startnlx = trialtimes['Begin_s'][TRIAL]+trialtimes['NLX_offset'][TRIAL]
    endnlx = trialtimes['End_s'][TRIAL]+trialtimes['NLX_offset'][TRIAL]
    trialstart = np.argmin(abs(behavior_time-startnlx))
    trialend= np.argmin(abs(behavior_time-endnlx))
    
    timerangevel = behavior_time[int(trialstart):int(trialend)] - behavior_time[int(trialstart)]
    vel = velocity[int(trialstart):int(trialend)] 
    plt.plot(timerangevel, vel*size_speedcurve+y[-1], color='k',linewidth=1)
    
    #plot linear position
    lin = linear_pos[int(trialstart):int(trialend)] 
    lin = lin-120 if np.nanmin(lin)==120 else lin
    plt.plot(timerangevel, lin*size_speedcurve+y[-1],color='#0f9848ff',marker='o',linestyle=None,markersize=0.5)
    
    plt.xlim( timerangevel[0]-2, timerangevel[-1]+3 )
    plt.yticks([])
    plt.suptitle('trial '+str(TRIAL)+', max speed: '+str(round(max(vel))))
    
    # plt.xticks([0,5,10,15])
    # plt.savefig("C://Users//hanna//Documents//Postdoc//2026//Marie Curie Fellowship//Figures//hipp spiking.svg")
    
    plt.show()

#%% General parameters  for decoding

region='HC' #decoding region
settings = utilities.get_decodingsettings(region)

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

decode_bin=0.05

#%% Plot example

animal = "Ignacio" #pick an animal

# Load and plot the decoded trials
params = utilities.get_parameters(animal)

SESSION = 12 #pick a session
trialindex = [16,17,20] #np.arange(50) #[24] #[15,22] #[24,39,42]

# Load and plot the decoded trials
params = utilities.get_parameters(animal)

# Get the right folders
date = params['Alldates'][SESSION]
session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
folders, folder = utilities.concatenate_sessions(session_number, params)
save_folder = folder+"processed/"+indextype+"/"

save_folder_region = folder+"processed/"+indextype+"/"+region+"/"

"""load decoded trials"""
#load the previously save spike features
with open(save_folder_region+"decoded_trials.pkl", "rb") as file:
    Decoding_data= pickle.load(file)
posteriors = Decoding_data["posteriors"]
posterior_timebins = Decoding_data["posterior_timebins"]
real_positions = Decoding_data["real_positions"]

trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])

for TRIAL in trialindex: #range(len(posteriors)): #trialindex: #
    
    timebins = posterior_timebins[TRIAL].center - posterior_timebins[TRIAL].center[0]
    trialsegment = fklab.segments.Segment( np.hstack((timebins[0],timebins[-1])) )

    totalsubplots = 5
    fig,ax = plt.subplots(totalsubplots,1,dpi=400,figsize=(9,6))
    gs = fig.add_gridspec(totalsubplots,1)

    for ARMS in range(narms):
    
        posbins = grid_vector[posterior_segmentation[ARMS]]
        segmented_posterior = posteriors[TRIAL][:,posterior_segmentation[ARMS]]
        
        ax[ARMS].imshow( segmented_posterior.T, aspect='auto',cmap='Greys',origin='lower',
                        extent=[timebins[0],timebins[-1],posbins[0],posbins[-1]],vmin=0,vmax=0.8)

    #plot real position:
    for pos,time in zip(real_positions[TRIAL],timebins):
        if ~np.isnan(pos):
            findarm = np.flatnonzero( np.hstack([ arm_segments[ARM].contains(pos)[0] for ARM in range(len(arm_segments)) ]) )
            ax[arm_segments_index[int(findarm)]].plot( time,pos,color='#0f9848ff',marker='o',linestyle=None,markersize=2 )
    
    #set the axes off for all subplots
    for AX in range(totalsubplots):
        ax[AX].xaxis.set_visible(False)
        ax[AX].yaxis.set_visible(False)
        ax[AX].set_xlim(0,4) #timebins[0],timebins[-1])
    #only show the x axis for the bottom one
    ax[AX].xaxis.set_visible(True)
    ax[AX].set_xlabel('Time (s)')
    
    plt.suptitle(animal+' session: '+str(SESSION)+', trial: '+str(TRIAL))
    
    # plt.xticks([0,1,2,3,4])
    # plt.savefig("C://Users//hanna//Documents//Postdoc//2026//Marie Curie Fellowship//Figures//hipp decoding.svg")

    plt.show()

