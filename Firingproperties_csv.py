#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 14 15:12:26 2022

@author: hanna
"""
# import libraries:
import numpy as np
import pandas as pd
from glob import glob
import fklab.segments  # import utilities to wpork with time segments
from fklab.signals.time_alignment import TimeAlignment
from pathlib import Path
from fklab.spikes.Kilosort import KiloSortResult
import fklab.utilities.yaml as yaml  # import tools to parse YAML
import h5py 
import fklab.geometry.shapes
#import scipy.stats as scistats
import matplotlib.pyplot as plt
import pickle
import fklab.signals.theta as fklabtheta
import fklab.statistics.information as fklabinfo
import fklab.statistics.circular.circular as circstats
#import math

import functions.utilities as utilities

# import fklab.signals.filter.filter as fklabfilter
# import scipy.signal as scipysignal

import warnings
warnings.filterwarnings("ignore")

#%% Set parameters

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

#parameters for ripple modulation
timebins=np.arange(-1, 0.55, 0.025)  # 25 ms bins
timebin_params=dict()
timebin_params['timebins'] = timebins
timebin_params['timebin_segments'] = fklab.segments.Segment( np.vstack(( timebins[np.arange(0,len(timebins)-1)],timebins[np.arange(1,len(timebins))] )).T )
timebin_params['postripple_window'] = np.intersect1d(np.flatnonzero(timebins > 0), np.flatnonzero(timebins <= 0.2))
timebin_params['preripple_window'] = np.intersect1d(np.flatnonzero(timebins > -1), np.flatnonzero(timebins < 0 ))

#for taking the mean instead of the peak of the modulation:
timebin_params_mean = timebin_params.copy()
timebin_params_mean['postripple_window']=np.intersect1d(np.flatnonzero(timebins > 0), np.flatnonzero(timebins <= 0.1))

#parameters for spatial selectivity
grid_resolution = 5 #2 is used for decoding, but for spatial selectivity, 5 is better
armlength=60
narms=4
grid_vector=np.arange(0,armlength*narms,grid_resolution)

#general parameters
regions = ["PFC","HC"]  # region of which to check the ripple modulation
subregions = ['ACC','PLC','ILC']
dvregions = ['dorsal','ventral']
allregions = ['HC','dorsal','ventral'] #'ACC','PLC','ILC']

colorsall = ['k','olive','steelblue']

#example if you want to delete previously stored variables from the df:
#if 'thetaphase_HC' in df.keys():
#    df = df.drop('thetaphase_HC',axis=1)
#if 'thetaphase_PFC' in df.keys():
#    df = df.drop('thetaphase_PFC',axis=1)

#%% Initialize csv file for all sessions

"""careful! this overwrites the csv files that are already stored per session"""

# columnames = ['animal','session','region','depth']

# for animal in animals:

#     # Get the parameters per animal
#     params = utilities.get_parameters(animal)
    
#     for SESSION in range(len(params["Alldates"])):
        
#         if animal =="Dave" and params["Alldates"][SESSION]=='2020-07-14':
#             continue #skip this session because there were no good clusters within the subregions
        
#         #Initialize the columns for the csv file
#         for cat in columnames: 
#             vars()[cat+'_vector']=[]
        
#         folders, folder = utilities.concatenate_sessions(SESSION, params)
        
#         for region in regions:

#             # open the kilosort results from the region of interest
#             if Path(folder + "/processed/spikesorting" + region).exists():
#                 spikesortingfolder = folder + "/processed/spikesorting" + region
#                 clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
#                 good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
#             else:
#                 good_clusters_id=[]
                
#             #if there were no good clusters found, there is no point
#             if len(good_clusters_id)==0:
#                 print('No good clusters found '+region)
#                 continue
                        
#             """loop through all clusters and get the subregion """
#             for CLUSTER in range(len(good_clusters_id)):

#                 #extract the subregion
#                 c = good_clusters_id[CLUSTER]
#                 depth=clusterinfo["depth"][int(np.flatnonzero(clusterinfo["id"].values==c))]
#                 if region=='PFC':
#                     subregion = [ sub for sub in subregions if depth in params["channames_"+sub] ]
#                     subregion = subregion[0] if len(subregion)==1 else 'nan'
#                 else:
#                     subregion = "HC"
                        
#                 """Add the information to the right vectors"""
#                 vars()['animal_vector'].append( animal )
#                 vars()['session_vector'].append( SESSION )
#                 vars()['region_vector'].append( subregion )
#                 vars()['depth_vector'].append( depth )
#         #Save the csv files per session
#         #if len(vars()['animal_vector'])>0: #some data has to have been saved at least (there is no data in the case of no HC clusters and no good PFC clusters)
#         data=[]
#         for cat in columnames:
#             if len(vars()[cat+'_vector'])==0: #if this vector was not appended (when there was no sleep session)
#                 data.append( np.vstack( [np.nan] * data[-1].shape[0] ) ) #append a vector of NaNs
#             else:
#                 data.append( np.vstack(vars()[cat+'_vector']) )
#         data=np.hstack(data)
#         df = pd.DataFrame(data=data,columns=columnames)   
#         df.to_csv(folder+"processed/FiringPropertiesPerCluster.csv", encoding="utf-8", index=False)
                        
#         print("Session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
        
#     print(animal + " done")

# print("initializing done")
    
#%% Then loop through all animals and indextypes and get the ripple modulation scores (1 for awake, 1 for ITI and 1 for sleep)
    
indextypes=['awake'] #,'ITI','sleep']

shortcolumnames = ['ripplemodulation_zscore','ripplemodulation_pval',
                   'ripplemodulation_mean_zscore','ripplemodulation_mean_pval']
columnames=[]
for indextype in indextypes:
    for s in shortcolumnames:
        columnames.append(indextype+'_'+s)

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
               
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        for cat in columnames: 
            vars()[cat+'_vector']=[]

        for region in regions: #HC or PFC probe

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
            
            for indextype in indextypes:
                
                save_folder = folder+"processed/"+indextype+"/"
                
                #for saving the hdf5 files for PFC ripple modulation:
                zscorevectors=[]
                depthsave=[]
                pvalsave=[]
                
                #initialize NaN vectors the length of the data frame
                if not Path(save_folder+'/ripple_segments.hdf5').exists(): #if there were no ripples for this indextype, skip it
                    for s in shortcolumnames:
                        vars()[indextype+'_'+s+'_vector']=[np.nan] * df.shape[0] 
                    continue

                #load trials (nlx time, specific to indextype)
                with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
                    trials=fklab.segments.Segment(h5f['trials'][:])

                #load ripples (nlx time, specific to indextype)    
                with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
                    ripple_segments = fklab.segments.Segment( h5f['ripple_segments'][:] )

                # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
                filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
                # load the time alignment result(s) for the AP files
                ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]

                """loop through all clusters and get the ripple modulation score """
                for CLUSTER in range(len(good_clusters_id)):

                    #map the spikes from this cluster to nlx time
                    c = good_clusters_id[CLUSTER]
                    Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                    spiketimescluster = []
                    for TIMEMAP in range(len(ta)):
                        index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                               np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                        tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                        spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                    spiketimescluster = np.hstack(spiketimescluster)
                    spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
                    
                    #firingcount = np.sum( [ trials[T].contains(spiketimescluster)[1] for T in range(len(trials)) ] )
                    #firingrate = firingcount / np.sum(trials.duration)
                    
                    zscore,pval,zscorevector = utilities.ripple_modulation(ripple_segments,spiketimescluster,timebin_params)
                    #compute the score based on the mean of the postripple window rather than the peak
                    zscoremean,pvalmean,_ = utilities.ripple_modulation(ripple_segments,spiketimescluster,timebin_params_mean,usemean=True)

                    """Add the information to the right vectors"""
                    vars()[indextype+'_ripplemodulation_zscore_vector'].append( zscore )
                    vars()[indextype+'_ripplemodulation_pval_vector'].append( pval )
                    #vars()[indextype+'_firingrate_vector'].append( firingrate )
                    
                    vars()[indextype+'_ripplemodulation_mean_pval_vector'].append( pvalmean )
                    vars()[indextype+'_ripplemodulation_mean_zscore_vector'].append( zscoremean )
                        
                    if region=='PFC':
                        zscorevectors.append( zscorevector )
                        pvalsave.append( pval )
                        clusternr = len( vars()[indextype+'_ripplemodulation_zscore_vector'] ) -1
                        depthsave.append( df['depth'].values[clusternr] )
                        
                #For each indextype, save the full z-score vectors, to make the line plots of SWR modulation
                if region=='PFC':
                    if Path(save_folder+'/ripple_segments.hdf5').exists(): #only if there were SWRs for this session
                        with h5py.File(save_folder+'ripple_modulationPFC.hdf5', 'w') as h5f: 
                            h5f['ripple_modulation'] = np.vstack(zscorevectors)
                            h5f['time_bins'] = np.hstack(timebins[0:-1])
                            h5f['depths'] = np.hstack( depthsave )  
                            h5f['pvalues'] = np.hstack( pvalsave )      
        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
    
print("SWR modulation done")              

#%% Get the firing rates per indextype

indextype='awake' #,'ITI','sleep']

columnames = ['firingrate_perarea']

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
               
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        for cat in columnames: 
            vars()[cat+'_vector']=[]
        
        save_folder = folder+"processed/"+indextype+"/"

        #load trials (nlx time, specific to indextype)
        if not Path(save_folder+'/trials.hdf5').exists(): #if there were no ripples for this indextype, skip it
            for s in shortcolumnames:
                vars()[indextype+'_'+s+'_vector']=[np.nan] * df.shape[0] 
            continue
        
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
        
        #if indextype=='awake':
        """ Get the total time spent in each position bin for calculating spatial specificity"""
        #loop through the trials and get the segments of time (in nlx time) for each position on the track
        ## Maze data
        with open(folder + "processed/graph_maze.yaml", "r") as file: 
              graph_maze = yaml.unsafe_load(file)
        ## Behavioral data
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
        xpos = np.hstack(pd.Series(xypos[:,0]).interpolate()) 
        ypos = np.hstack(pd.Series(xypos[:,1]).interpolate()) 
        xypos = np.vstack((xpos,ypos)).T
        
        linear_pos = graph_maze.point2path(xypos)[0]
        #get the time for each binned position on the maze
        timespent = np.zeros(len(grid_vector))
        time_per_pos = [[] for N in range(len(grid_vector))]
        for TRIAL in range(len(trials)):
            startrow = np.argmin(abs(behavior_time-trials.start[TRIAL]))
            endrow = np.argmin(abs(behavior_time-trials.stop[TRIAL]))
            linpostrial=linear_pos[startrow:endrow]
            timetrial = behavior_time[startrow:endrow]
            for pos in range(len(grid_vector)): #for each binned position
                findpos = np.intersect1d(np.flatnonzero(linpostrial>=grid_vector[pos]),np.flatnonzero(linpostrial<(grid_vector[pos]+grid_resolution)) )
                timerangenlx = fklab.segments.Segment.fromindices(findpos,timetrial) #get the segment(s) of time spent at this position in nlx time
                timespent[pos] += np.sum(timerangenlx.duration)
                time_per_pos[pos].append( timerangenlx )
                
        for region in regions: #HC or PFC probe

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
            
                # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
            filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
            # load the time alignment result(s) for the AP files
            ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]

            """loop through all clusters and get the ripple modulation score """
            for CLUSTER in range(len(good_clusters_id)):

                #map the spikes from this cluster to nlx time
                c = good_clusters_id[CLUSTER]
                Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                spiketimescluster = []
                for TIMEMAP in range(len(ta)):
                    index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                           np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                    tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                    spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                spiketimescluster = np.hstack(spiketimescluster)
                spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
                
                # firingcount = np.sum( trials.contains(spiketimescluster)[1] )
                # firingrate = firingcount / np.sum(trials.duration)
                
                firingrate_perarea = []
                for pos in range(len(grid_vector)):
                    if len(time_per_pos[pos])>0:
                        temptime = fklab.segments.Segment( np.vstack(time_per_pos[pos]) )
                        firingcount = np.sum( temptime.contains(spiketimescluster)[1])
                        firingrate_perarea.append( firingcount / np.sum(temptime.duration) )
                        
                """Add the information to the right vectors"""
                vars()['firingrate_perarea_vector'].append( np.max(firingrate_perarea) )
                     
        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
    
print("SWR modulation done")

#%% Check for putative fast spiking interneurons

indextype='awake' #,'ITI','sleep']

columnames = ['fast_interneurons'] #mark the putative fast-spiking interneurons based on the waveform features and firing rate
count_interneurons = 0

plotcount=20

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
               
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        for cat in columnames: 
            vars()[cat+'_vector']=[]
        
        save_folder = folder+"processed/"+indextype+"/"

        #load trials (nlx time, specific to indextype)
        if not Path(save_folder+'/trials.hdf5').exists(): #if there were no ripples for this indextype, skip it
            for s in shortcolumnames:
                vars()[indextype+'_'+s+'_vector']=[np.nan] * df.shape[0] 
            continue
        
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])

                
        for region in regions: #HC or PFC probe

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
                
                spikeclusters = np.load(spikesortingfolder+'/spike_clusters.npy')
                
                spikeclusters = np.load(spikesortingfolder+'/spike_clusters.npy')
                spiketemplates = np.load(spikesortingfolder+'/spike_templates.npy')
                templates = np.load(spikesortingfolder+ "/templates.npy")
                good_clusters_chan = clusterinfo['ch'][np.flatnonzero(clusterinfo['group']=="good")].values
                
                halfwidth=[]
                for CLUSTER in range(len(good_clusters_id)):
                    clusterindex = np.flatnonzero(spikeclusters==good_clusters_id[CLUSTER])
                    clustertemplates = np.unique( spiketemplates[clusterindex] )
                    
                    temphalfwidth=[]
                    for T in range(len(clustertemplates)):
                        waveform = templates[int(clustertemplates[T])][:,good_clusters_chan[CLUSTER]]
                        localmin = np.argmin(waveform)
                        halfpeak = np.min(waveform) / 2
                        findstart = np.argmin(abs( waveform[0:localmin] - halfpeak) )
                        findend = np.argmin(abs( waveform[localmin:] - halfpeak) ) + localmin
                        
                        temphalfwidth.append( findend - findstart )

                    halfwidth = np.min(temphalfwidth) #in case there was more than on template, choose the most narrow one
                    clusternr = len(vars()['fast_interneurons_vector']) 
                    if halfwidth<5 and df['awake_firingrate'][clusternr]>17:
                        if plotcount<20:
                            plt.figure(dpi=400)
                            plt.title(animal+' session '+str(SESSION)+', cluster '+str(CLUSTER)+' firing rate '+str(int(df['awake_firingrate'][clusternr])))
                            plt.plot(waveform)
                            plt.plot(findstart,waveform[findstart],'ro')
                            plt.plot(findend,waveform[findend],'ro')
                            plt.show()
                            plotcount+=1
                        
                        count_interneurons += 1
                        
                        vars()['fast_interneurons_vector'].append( 1 )
                    else:
                        vars()['fast_interneurons_vector'].append( 0 )
                        
        #load the csv file again before adding the columns, in case something changed in the meantime (running something else in parallel)
        df = pd.read_csv(file_name)
        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")

print("fast-spiking interneurons done")
    
#%% load the saved SWR modulation z-score vectors and add the mean of the post-SWR window in addition to the peak
    
indextypes=['awake','ITI','sleep']
postSWR = np.intersect1d(np.flatnonzero(timebins > 0), np.flatnonzero(timebins <= 0.1)) #timebin_params['postripple_window']

columnames = [indextype+'_ripplemodulation_mean_zscore' for indextype in indextypes ]

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
               
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        #initialize NaN vectors the length of the data frame
        for cat in columnames: 
            vars()[cat+'_vector']=[]

        PFCindex = np.flatnonzero( df['region'].values!="HC" ) 
        
        for indextype in indextypes:
            
            vars()[indextype+'_ripplemodulation_mean_zscore_vector'] = [np.nan] * df.shape[0]
            
            #load previously save SWR modulation vectors
            save_folder = folder+"processed/"+indextype+"/"
            if Path(save_folder+'ripple_modulationPFC.hdf5').exists():
                with h5py.File(save_folder+'ripple_modulationPFC.hdf5', 'r') as h5f: 
                    ripplemod = h5f['ripple_modulation'][:]
                
                meanzscores = np.nanmean(ripplemod[:,postSWR],axis=1)
                    
                """Add the information to the right vectors"""
                for I in range(len(PFCindex)):
                    vars()[indextype+'_ripplemodulation_mean_zscore_vector'][PFCindex[I]] = meanzscores[I]
  
        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
    
print("SWR modulation done")

#%% Find mixed SWR-modulated clusters
    
indextypes=['awake'] #,'ITI','sleep']

shortcolumnames = ['mixed_ripplemodulation_pval']
columnames=[]
for indextype in indextypes:
    for s in shortcolumnames:
        columnames.append(indextype+'_'+s)

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
               
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        for cat in columnames: 
            vars()[cat+'_vector']=[]

        for region in regions: #HC or PFC probe

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
            
            for indextype in indextypes:
                
                save_folder = folder+"processed/"+indextype+"/"
                
                #initialize NaN vectors the length of the data frame
                if not Path(save_folder+'/ripple_segments.hdf5').exists(): #if there were no ripples for this indextype, skip it
                    for s in shortcolumnames:
                        vars()[indextype+'_'+s+'_vector']=[np.nan] * df.shape[0] 
                    continue

                #load trials (nlx time, specific to indextype)
                with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
                    trials=fklab.segments.Segment(h5f['trials'][:])

                #load ripples (nlx time, specific to indextype)    
                with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
                    ripple_segments = fklab.segments.Segment( h5f['ripple_segments'][:] )

                # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
                filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
                # load the time alignment result(s) for the AP files
                ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]

                """loop through all clusters and get the ripple modulation score """
                for CLUSTER in range(len(good_clusters_id)):

                    #map the spikes from this cluster to nlx time
                    c = good_clusters_id[CLUSTER]
                    Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                    spiketimescluster = []
                    for TIMEMAP in range(len(ta)):
                        index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                               np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                        tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                        spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                    spiketimescluster = np.hstack(spiketimescluster)
                    spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
                    
                    pval = utilities.mixed_ripple_modulation(ripple_segments,spiketimescluster,timebin_params)

                    """Add the information to the right vectors"""
                    vars()[indextype+'_mixed_ripplemodulation_pval_vector'].append( pval )

        # Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
    
print("mixed SWR modulation done")

#%% Add the spatial specificity

plotcount = 20 #set to zero to plot the first 20 spatial tuning examples
columnames = ['spatialtuning','peaklocation','spatialtuning_pval']
indextype='awake'

#also save all firing rates per maze bin for plotting ratemaps
ripplemod=['excited','inhibited','unmodulated']

alldict=dict()
for sub in dvregions:
    alldict[sub]={}
    for swr in ripplemod:
        alldict[sub][swr]={'ratemap_norm': [],
                           'ratemap_raw': [],
                           'tuningscore':[]}

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
        
        #Save the csv files per session in case there is a bug an the loop has to stop
        for cat in columnames: 
            vars()[cat+'_vector']=[]
    
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        #load trials (nlx time, specific to indextype)
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
        
        #remove ripples from trial times (so that activity during SWRs is not counted in the spatial tuning)
        if Path(save_folder+'/ripple_segments.hdf5').exists():
            with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
                test_epochs = fklab.segments.Segment( h5f['ripple_segments'][:] )
            
            newtrials = []
            for TRIAL in range(len(trials)):
                exclude = fklab.segments.Segment( np.vstack([test_epochs.intersection(trials[TRIAL]).start, test_epochs.intersection(trials[TRIAL]).start+0.200]).T ) #add 200 miliseconds, because this is the window in which PFC neurons tend to respond
                subtrials = trials[TRIAL].exclusive(exclude)
                newtrials.append(subtrials)
                """ plot to see if it makes sense
                plt.figure(dpi=400)
                plt.plot( np.linspace(trials[TRIAL].start,trials[TRIAL].stop,num=100),np.hstack([1]*100),'b')
                for SUBTRIAL in range(len(subtrials)):
                    plt.plot( np.linspace(subtrials[SUBTRIAL].start,subtrials[SUBTRIAL].stop,num=100),np.hstack([2]*100),'r')
                for RIPPLE in range(len(test_epochs)):
                    plt.axvline(test_epochs[RIPPLE].start,color='k')
                plt.xlim(trials[TRIAL].start,trials[TRIAL].stop)
                plt.ylim(0,4)
                """
            trials = fklab.segments.Segment( np.vstack(newtrials) )
            
        """ Get the total time spent in each position bin for calculating spatial specificity"""
        #loop through the trials and get the segments of time (in nlx time) for each position on the track
        ## Maze data
        with open(folder + "processed/graph_maze.yaml", "r") as file: 
              graph_maze = yaml.unsafe_load(file)
        ## Behavioral data
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
        xpos = np.hstack(pd.Series(xypos[:,0]).interpolate()) 
        ypos = np.hstack(pd.Series(xypos[:,1]).interpolate()) 
        xypos = np.vstack((xpos,ypos)).T
        
        linear_pos = graph_maze.point2path(xypos)[0]
        #get the time for each binned position on the maze
        timespent = np.zeros(len(grid_vector))
        time_per_pos = [[] for N in range(len(grid_vector))]
        concat_time = [[] for N in range(len(grid_vector))]
        cumdur = np.hstack(( 0, np.cumsum(trials.duration) ))
        for TRIAL in range(len(trials)):
            startrow = np.argmin(abs(behavior_time-trials.start[TRIAL]))
            endrow = np.argmin(abs(behavior_time-trials.stop[TRIAL]))
            linpostrial=linear_pos[startrow:endrow]
            timetrial = behavior_time[startrow:endrow]
            for pos in range(len(grid_vector)): #for each binned position
                findpos = np.intersect1d(np.flatnonzero(linpostrial>=grid_vector[pos]),np.flatnonzero(linpostrial<(grid_vector[pos]+grid_resolution)) )
                timerangenlx = fklab.segments.Segment.fromindices(findpos,timetrial) #get the segment(s) of time spent at this position in nlx time
                timespent[pos] += np.sum(timerangenlx.duration)
                time_per_pos[pos].append( timerangenlx )
                concat_time[pos].append( timerangenlx - trials.start[TRIAL] + cumdur[TRIAL] )
                    
        for region in regions:

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
            

            # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
            filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
            # load the time alignment result(s) for the AP files
            ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]
                
            """loop through all clusters and get the spatial tuning score"""
            for CLUSTER in range(len(good_clusters_id)):
                
                #initialize one score for each cluster
                spatialindex = np.nan #a score of spatial specificity
                pval=np.nan
                peaklocation =np.nan
                
                #map the spikes from this cluster to nlx time
                c = good_clusters_id[CLUSTER]
                Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                spiketimescluster = []
                for TIMEMAP in range(len(ta)):
                    index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                           np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                    tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                    spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                spiketimescluster = np.hstack(spiketimescluster)
                spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
                
                #get only the spiketimes during the periods on the maze
                spiketimesclustertrial = np.hstack([ spiketimescluster[trials[trial].contains(spiketimescluster)[0]] for trial in range(len(trials))])
                
                """get the spatial specificity score"""
                # si, spatial_result, shuffle_result, stats, posgrid = utilities.spatial_information(graph_maze,xypos,behavior_time,[spiketimesclustertrial],windows=trials)
                
                # spikerate = spatial_result['event_rate'][0]
                # spatialindex = si['bits/spike'][0]
                # pval = stats['bits/spike']['p-value'][0]
                # peaklocation = np.argmax(spikerate)

                #get the number of spikes per position bin
                spike_per_pos = np.zeros(len(grid_vector))                            
                for pos in range(len(grid_vector)):
                    if len(time_per_pos[pos])>0:
                        temptime = fklab.segments.Segment( np.vstack( time_per_pos[pos] ) ) #the segments of time spent with this head direction
                        for SEGMENT in range(len(temptime)):
                            nspikes = int( temptime[SEGMENT].contains(spiketimesclustertrial)[1] )
                            spike_per_pos[pos]+=nspikes
                
                #if np.sum(spike_per_pos)>50: #if there are only very few spikes, this can give an unrealistically high score

                spikerate = spike_per_pos / timespent
                spatialindex = fklabinfo.spatial_information(spikerate,timespent)[0]
                
                grouped = np.sum(np.vstack([spike_per_pos[0:24],spike_per_pos[24:]]),axis=0)
                occupancy = np.sum(np.vstack([timespent[0:24],timespent[24:]]),axis=0)
                grouped_spikerate = grouped / occupancy #divide by the time spent to get the rate in Hz
                
                smoothed = fklab.signals.smooth.smooth1d(grouped_spikerate,bandwidth=1.0, delta=1.0)
                
                # peaklocation = np.argmax(grouped_spikerate)
                
                # pval = utilities.get_spatial_information( spatialindex,timespent,concat_time,spiketimesclustertrial,trials )

                # if ~np.isnan(spatialindex):                                                
                #also add to the rate map for all clusters
                clusternr = len(vars()['spatialtuning_vector']) #you cannot take CLUSTER as the cluster number because the PFC and HC data are stored under each other
                sub = df['region_dv'][clusternr]
                if str(sub)!='nan' and str(sub)!='HC' and ~np.isnan(df['awake_ripplemodulation_pval'][clusternr]):
                    
                    if df['awake_ripplemodulation_pval'][clusternr]>=0.05:
                        swr = 'unmodulated'
                    else:
                        if df['awake_ripplemodulation_zscore'][clusternr]>0:
                            swr = 'excited'
                        elif df['awake_ripplemodulation_zscore'][clusternr]<0:
                            swr = 'inhibited'
 
                    zscore = (grouped_spikerate - np.mean(grouped_spikerate)) /   np.std(grouped_spikerate) 

                    alldict[sub][swr]['ratemap_norm'].append(zscore)
                    alldict[sub][swr]['ratemap_raw'].append(smoothed)
                    alldict[sub][swr]['tuningscore'].append(spatialindex)
                    
                #plot some examples
                if plotcount<20: # and np.round(spatialindex,1)==0.2: #or np.round(spatialindex,1)==0.1):
                    plotcount+=1
  
                    vmax = np.max(spikerate)
                    pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                    title = 'Cluster '+str(CLUSTER)+' SI='+str(np.round(spatialindex,2))+', '+pstring+', max='+str(int(vmax))

                    utilities.plot_ratemap(spikerate,cmap='viridis',title=title,vmin=0,vmax=vmax)

                    # plt.figure(dpi=400,figsize=(5,5))
                    # plt.title(title)
                    # plt.plot(np.arange(24),spikerate[0:24],'k',lw=3)
                    # plt.plot(np.arange(24),spikerate[24:],'k',lw=3)
                    # plt.ylim(bottom=0)
                    # plt.xticks([0,11.5,23],['start','center','end'])
                    # plt.show()
                        
                """Add the information to the right vectors"""
                vars()['spatialtuning_vector'].append( spatialindex )
                vars()['spatialtuning_pval_vector'].append( pval )
                vars()['peaklocation_vector'].append( peaklocation )
        
        #load the csv file again before adding the columns, in case something changed in the meantime (running something else in parallel)
        # df = pd.read_csv(file_name)
        # #Add the vector to the csv file of this session
        # for cat in columnames:
        #     df[cat] = np.vstack(vars()[cat+'_vector'])
        # df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")

#save the spatial specificity rate maps
statsfolder = 'stats/'

with open(statsfolder+"spatial_ratemap.pkl", "wb") as file:
    pickle.dump(alldict, file)

print("spatial specificity done")
    
#%% Add head direction preference

#extra stuff for plotting the examples of head direction modulation
plotexamples = False
plotcount=40 #set to 0 to plot the first 40 head direction preference graphs

learning=['all','notlearnt','learnt']
directioncats=[['predictive','nonpredictive'],['north','south'],['left','right']]
directionlabels=['pred','allo','ego']

#head direction index: get a value between -1 (away from goal) and 1 (towards goal) for the spiking preference of each cluster
#head direction pvalue: is the firing rate between the towards the goal and away from the goal significantly dfferent? (independent samples t-test of rate per trial)
#head direction shuffled index: the index based on shuffled values
#head direction shuffled pvalue: the pvalue based on the shuffled population (monte carlo pvalue)
rawnames = ['headdir_index','headdir_pval','headdir_sh_index','headdir_sh_pval']
columnames = []
for dl in directionlabels:
    for r in rawnames:
        columnames.append( r+'_'+dl )

headdircats = ["TowardsTaken","TowardsNontaken"] 
includeareas = ['Platform1','Arm1','Platform3','Arm3'] #include start arms and platforms

#keep track of the durations in each category (is there a behavioral bias?)
alldurations=dict()
for l in learning:
    alldurations[l]=dict()
    for d in np.hstack(directioncats):
        alldurations[l][d]=[] #append the average duration per session

indextype='awake'

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
        
        #Save the csv files per session in case there is a bug an the loop has to stop
        for cat in columnames: 
            vars()[cat+'_vector']=[]
            
        sessiondict = dict()
        for l in learning:
            sessiondict[l]=dict()
            for d in np.hstack(directioncats):
                sessiondict[l][d]=0
        
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)
        ## Behavioral data
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
        headdir = np.hstack([behavior[FOLDER]['head_direction'][:] for FOLDER in range(len(behavior))])
        headdir = np.hstack(pd.Series(headdir).interpolate()) #interpolate the head direction so that there are no missing values
        #extract the areas per position
        Areas = utilities.get_areas(plusmaze,xypos)
        
        #load trials (nlx time, specific to indextype)
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
        
        """ plot some example traces """
        if plotexamples:
            utilities.plot_exampleheaddirections(includeareas,Areas,behavior_time,xypos,headdir,plusmaze,trials,animal,folder)
            
        #remove ripples from trial times (so that activity during SWRs is not counted in the head direction tuning)
        if Path(save_folder+'/ripple_segments.hdf5').exists():
            with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
                test_epochs = fklab.segments.Segment( h5f['ripple_segments'][:] )
            
            subtrials = []
            for TRIAL in range(len(trials)):
                exclude = fklab.segments.Segment( np.vstack([test_epochs.intersection(trials[TRIAL]).start, test_epochs.intersection(trials[TRIAL]).start+0.200]).T ) #add 200 miliseconds, because this is the window in which PFC neurons tend to respond
                subtrials.append( trials[TRIAL].exclusive(exclude) )
        else: #if there were no SWRs
            subtrials=trials

        #get all segments in at the start of the maze (starplatforms, arm and center)
        findareas = [ any( a == includeareas ) for a in Areas ]
        centersegments = fklab.segments.Segment.fromlogical( np.hstack(findareas), behavior_time )
        #include only parts during trials (if a position during rest happens to fall within a maze area, dont include it)
        centersegments = centersegments.intersection(trials[[trial for trial in range(len(trials))]])
        centersegments = centersegments.join(gap=1) #join segments together with a gap of less than 1 second
        centersegments = centersegments[np.flatnonzero(centersegments.duration>0.5)] #only include durations of more than 0.5 s
        
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
        
        """ get the head direction information for each point on the maze """              
        timesegments=dict()
        for d in np.hstack(directioncats):
            timesegments[d]=dict()
            for TRIAL in range(len(trials)):
                timesegments[d][TRIAL] = []
        #save the durations seperately
        timesegments_dur = dict()
        for d in np.hstack(directioncats):
            timesegments_dur[d] = np.zeros(len(trials))
        #keep track of how many trials in each learning category
        ntrials_all=0
        ntrials_notlearnt=0
        ntrials_learnt=0
        for TRIAL in range(len(trials)):
            startrow = np.argmin(abs(behavior_time-trials.start[TRIAL]))
            endrow = np.argmin(abs(behavior_time-trials.stop[TRIAL]))
            tempareas = np.hstack(Areas[np.intersect1d(np.arange(startrow,endrow),np.argwhere(Areas.astype(str)!='nan'))] )
            armnumbers = [tempareas[s][-1] for s in range(len(tempareas)) if tempareas[s][-1].isdigit()]
            armnumbers = [ int(armnumbers[0]), int(armnumbers[-1]) ] #save the first and the last armnumber (startarm and goal arm), -1 to make the index start from 0
            
            ltrial = ['all'] #learning
            ntrials_all+=1
            if 'Learningcurve' in list(trialtimes.keys()):
                if 'Early' in str(trialtimes['Learningcurve'][TRIAL]) or 'Middle' in str(trialtimes['Learningcurve'][TRIAL]):
                    ltrial.append( 'notlearnt' )
                    ntrials_notlearnt+=1
                elif 'Stable' in str(trialtimes['Learningcurve'][TRIAL]) or 'Reinst' in str(trialtimes['Learningcurve'][TRIAL]):
                    ltrial.append( 'learnt' )
                    ntrials_learnt+=1
            
            possiblearms=[[1,3],[2,4]] #startarm 1 and 3, end arm 2 and 4
            if armnumbers[0] in possiblearms[0] and armnumbers[1] in possiblearms[1]: #exclude trials where the animal went straight or back
                
                for SUB in range(len(subtrials[TRIAL])): #segments without SWRs
                    startarmsection = subtrials[TRIAL][SUB].intersection(centersegments)
                    
                    for SA in range(len(startarmsection)):
                        startrow = np.argmin(abs(behavior_time-startarmsection[SA].start))
                        endrow = np.argmin(abs(behavior_time-startarmsection[SA].stop))
                        
                        if len(headdir[startrow:endrow])>0:
                            newangle,interpretation=utilities.flipangle(armnumbers[0],armnumbers[1],headdir[startrow:endrow],plusmaze,plotexamples=False,trialtime=behavior_time[startrow:endrow],folder=folder)
                            #print(np.unique(interpretation))                                           #plotexamples=True,trialtime=behavior_time[startrow:endrow],folder=folder)
                            #get the time segments for each head direction category
                            for hcat in headdircats:
                                
                                findcat = np.hstack(interpretation)==hcat
                                if np.sum(findcat.astype(int))>0:
                                    timerangenlx = fklab.segments.Segment.fromlogical( findcat,behavior_time[startrow:endrow])
                                    
                                    headdirkeys = ['predictive'] if hcat=='TowardsTaken' else ['nonpredictive']
                                    
                                    #convert to north/south
                                    if (hcat=="TowardsTaken" and armnumbers[1]==4) or (hcat=="TowardsNontaken" and armnumbers[1]==2):
                                        headdirkeys.append( 'north' )
                                    elif (hcat=="TowardsTaken" and armnumbers[1]==2) or (hcat=="TowardsNontaken" and armnumbers[1]==4):
                                        headdirkeys.append( 'south' )
                                    #convert to left/right
                                    if (headdirkeys[-1]=="north" and armnumbers[0]==1) or (headdirkeys[-1]=="south" and armnumbers[0]==3):
                                        headdirkeys.append( 'left' )
                                    elif (headdirkeys[-1]=="north" and armnumbers[0]==3) or (headdirkeys[-1]=="south" and armnumbers[0]==1):
                                        headdirkeys.append( 'right' )                                    
                                    
                                    for d in headdirkeys:
                                        timesegments[d][TRIAL].append( timerangenlx )
                                        timesegments_dur[d][TRIAL] += np.sum(timerangenlx.duration)
                                        
                                    for l in ltrial:
                                        for d in headdirkeys:
                                            sessiondict[l][d] += np.sum(timerangenlx.duration)
                     
        for region in regions:      

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
                
            # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
            filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
            # load the time alignment result(s) for the AP files
            ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]
                                    
            """loop through all clusters and get the head direction preference score"""
            for CLUSTER in range(len(good_clusters_id)):

                for cat in columnames: 
                    vars()[cat+'_vector'].append( np.nan ) #by default append a NaN for each category (and then replace with the real values)

                #map the spikes from this cluster to nlx time
                c = good_clusters_id[CLUSTER]
                Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                spiketimescluster = []
                for TIMEMAP in range(len(ta)):
                    index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                            np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                    tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                    spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                spiketimescluster = np.hstack(spiketimescluster)
                spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
                                            
                #get the number of spikes per head direction category
                spikespercat = dict()
                for d in np.hstack(directioncats):
                    spikespercat[d] = np.zeros(len(trials))
                    for TRIAL in range(len(trials)):
                        if len(timesegments[d][TRIAL])>0:
                            temptime = fklab.segments.Segment( np.vstack( timesegments[d][TRIAL] ) )
                            countspikes = temptime.contains(spiketimescluster)[1]
                            spikespercat[d][TRIAL] = np.sum(countspikes)
                        
                for PL in range(len(directionlabels)):
                    
                    #there should be head directions in both categories (otherwise there is no comparing the spike rates)
                    if sessiondict['all'][directioncats[PL][0]]>0 and sessiondict['all'][directioncats[PL][1]]>0:

                        headdir_index,headdir_pval,shuffled_index,shuffled_pval = utilities.shuffle_headdirection(spikes1=spikespercat[directioncats[PL][0]],
                                                                                                                  spikes2=spikespercat[directioncats[PL][1]],
                                                                                                                  times1=timesegments_dur[directioncats[PL][0]],
                                                                                                                  times2=timesegments_dur[directioncats[PL][1]])
                                                                     
                        vars()['headdir_index_'+directionlabels[PL]+'_vector'][-1] = headdir_index
                        vars()['headdir_pval_'+directionlabels[PL]+'_vector'][-1] = headdir_pval
                        vars()['headdir_sh_index_'+directionlabels[PL]+'_vector'][-1] = shuffled_index 
                        vars()['headdir_sh_pval_'+directionlabels[PL]+'_vector'][-1] = shuffled_pval

                # if plotcount<40 and vars()['headdir_pval_pred_vector'][-1] <0.05:
                    
                #     plotcount+=1
                #     plt.figure(dpi=400,figsize=(2.5,5))
                #     pstring = 'p<.001' if headdir_pval<.001 else 'p='+'{0:.3f}'.format(headdir_pval)[1:]
                #     pstringns = 'p<.001' if headdir_pval_allo<.001 else 'p='+'{0:.3f}'.format(headdir_pval_allo)[1:]
                #     plt.title('prediction index: '+str(round(headdirtuning,2))+', '+pstring+', north/south: '+pstringns)
                #     tempvars = [predictiverate,nonpredictiverate,northrate,southrate]
                #     colors = ['peru','saddlebrown','silver','silver']
                #     for BAR in range(len(tempvars)):
                #         tempmean = np.mean(tempvars[BAR])
                #         tempsem = np.std(tempvars[BAR])/np.sqrt(len(tempvars[BAR]))
                #         plt.bar(BAR,tempmean,yerr=tempsem,color=colors[BAR],edgecolor='k',alpha=0.8)
                #     plt.ylabel('Firing rate (Hz)')
                #     plt.xticks(np.arange(len(tempvars)),['predictive','nonpredictive','North','South'])
                #     plt.show()

        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)
        
        #add the durations of the head directions to the dict
        for l in learning:
            ntrials = vars()['ntrials_'+l]
            if ntrials>0:
                for d in np.hstack(directioncats):
                    alldurations[l][d].append( sessiondict[l][d] / ntrials )
                
        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")

#save the behavioral bias for head directions
statsfolder = 'stats/'

with open(statsfolder+"bias_headdir.pkl", "wb") as file:
    pickle.dump(alldurations, file)
    
print("head direction done")

#%% Add theta phase locking scores

#columnames = ['thetaphase_HC_Z','thetaphase_HC_pval']
columnames = ['thetaphase_mean','thetaphase_rbar','thetaphase_pval','thetaphase_pval_rayleigh']
speed_threshold = 5

plotexamples = False
        
indextype='awake'

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
        
        #Save the csv files per session 
        for cat in columnames: 
            vars()[cat+'_vector']=[]
                
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
                        
        if 'sn_HC' not in params.keys(): #if there was no hippocampal probe, skip it
            for cat in columnames: 
                vars()[cat+'_vector']=[np.nan] * df.shape[0] 

        else:
                
            #load trials (nlx time, specific to indextype)
            with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
                trials=fklab.segments.Segment(h5f['trials'][:])
            
            """get the theta phase per time point from the LFP of both regions (HC & PFC) """
            #assign 'theta periods' based on a speed criterion of >5cm/s
            ## Maze data
            with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
                  plusmaze = yaml.unsafe_load(file)
            Scalingfactorpath = plusmaze['maze']['shapes']['track']['shape'].pathlength/ (armlength*narms)
            ## Behavioral data (localize output)
            positionhdf = "processed/epochs/training/position.hdf5"
            behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
            behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
            behavior_velocity = np.hstack([behavior[FOLDER]["velocity"][:] for FOLDER in range(len(behavior))])
            behavior_velocity = abs(behavior_velocity)/Scalingfactorpath
            behavior_velocity = np.asarray( pd.Series(behavior_velocity).interpolate() )
            #get theta epochs
            theta_epochs = fklab.segments.Segment.fromlogical(behavior_velocity > speed_threshold ,behavior_time)
            theta_epochs = [ theta_epochs.intersection(trials[TRIAL]) for TRIAL in range(len(trials)) ]
            #get the session number for each theta epoch (= just zeros for non-concatenated sessions)
            trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
            if "Session" in trialtimes.keys(): #for concatenated sessions
                sessionnumbers = np.hstack( [ [trialtimes["Session"][TRIAL]] * len(theta_epochs[TRIAL]) for TRIAL in range(len(trials)) ] )
            else:
                sessionnumbers = np.zeros(len(np.vstack(theta_epochs))).astype(int)
            theta_epochs = fklab.segments.Segment(np.vstack(theta_epochs))    
            #then get the theta phase per time point for the hippocampal LFP
            HCtheta_time,HCtheta_phase = utilities.get_thetaphasepertrial('HC',params,SESSION,sessionnumbers,theta_epochs) 
                    
            for region in regions:
    
                # open the kilosort results from the region of interest
                if Path(folder + "/processed/spikesorting" + region).exists():
                    spikesortingfolder = folder + "/processed/spikesorting" + region
                    clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                    good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                    result = KiloSortResult.load(spikesortingfolder + "/params.py")
                else:
                    good_clusters_id=[]
                    
                #if there were no good clusters found, there is no point
                if len(good_clusters_id)==0:
                    print('No good clusters found '+region)
                    continue
                               
                # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
                filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
                # load the time alignment result(s) for the AP files
                ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]
                      
                """loop through all clusters and get theta modulation score to HPC theta and PFC theta for each cluster"""
                for CLUSTER in range(len(good_clusters_id)):
                    
                    #initialize one score for each cluster
                    thetaphase_mean = np.nan 
                    thetaphase_rbar = np.nan
                    thetaphase_pval = np.nan
                    rayleighpval = np.nan
    
                    #map the spikes from this cluster to nlx time
                    c = good_clusters_id[CLUSTER]
                    Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                    spiketimescluster = []
                    for TIMEMAP in range(len(ta)):
                        index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                                np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                        tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                        spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                    spiketimescluster = np.hstack(spiketimescluster)
                    spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
    
                    phaselist=[]
                    for TRIAL in range(len(theta_epochs)):
                        timevector = HCtheta_time[TRIAL]
                        if len(timevector)>0:
                            spiketimesclustertrial = spiketimescluster[ np.flatnonzero(theta_epochs[TRIAL].contains(spiketimescluster)[0]) ]
                            for SPIKE in spiketimesclustertrial:
                                findtime = np.argmin(abs(timevector-SPIKE))
                                phaselist.append( HCtheta_phase[TRIAL][findtime] )

                    if len(phaselist)>20: #there should be at least 20 spikes (1 per bin)
    
                        #get the phase locking scores                        
                        # centerbins = phasebins[0:-1] + np.diff(phasebins)[0]/2 #get the center of the phase bins
                        # pval,z = utilities.rayleigh(centerbins,histdata)
                        rayleighpval,z = circstats.rayleigh(np.hstack(phaselist))
                        
                        pval,rbar = utilities.rayleigh_shuffle(phaselist,Nshuffle=1000,test='rbar')
                        mean,_,_ = circstats.mean(np.vstack(phaselist))
                        thetaphase_mean = mean
                        thetaphase_rbar = rbar
                        thetaphase_pval = pval
                        
                        """ plot some examples """
                        # #extract the subregion
                        clusternr = len(vars()['thetaphase_mean_vector']) #you cannot take CLUSTER as the cluster number because the PFC and HC data are stored under each other
                        sub = df['region_dv'][clusternr]
                        # plot examples
                        if plotexamples and pval<0.01 and str(sub)!='nan':
                            nbins=20 #= for the spiking per phase bin (supplementary fig S3)
                            rangephase = [-np.pi,np.pi]
                            histdata,phasebins = np.histogram(phaselist, bins=nbins,range=rangephase)
                            centerbins = phasebins[0:-1] + np.diff(phasebins)[0]/2 #get the center of the phase bins
                            
                            color = colorsall[int(np.flatnonzero(sub==np.hstack(allregions)))]
                            width = np.diff(phasebins)[0]

                            #polar plot
                            plt.figure(dpi=400)
                            ax = plt.subplot(projection='polar')
                            ax.bar(centerbins,histdata, fill=True, color=color,edgecolor='k',width=width, bottom=0.0,alpha=0.8)
                            ax.set_title('Cluster '+str(CLUSTER)+', rbar: '+str(round(rbar,2))+'p='+str(round(pval,4)))
                            ax.set_yticklabels([])
                            ax.set_theta_zero_location('S')
                            plt.show()
                        
                    """Add the information to the right vectors"""
                    vars()['thetaphase_mean_vector'].append( thetaphase_mean )
                    vars()['thetaphase_rbar_vector'].append( thetaphase_rbar )
                    vars()['thetaphase_pval_vector'].append( thetaphase_pval )
                    vars()['thetaphase_pval_rayleigh_vector'].append( rayleighpval )

        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
    
print("theta phase done")
    
#%% Add run/immobility index

plotexamples=False
plotcount=20 #set to 0 to plot the first 40 correlations between running speed and firing rate
   
speedbins =[[0, 5],[15,100]]
speedcats = ['immo','run']

columnames = ['runimmo_index','runimmo_pval','run_rate','immo_rate','swr_rate'] #['speed_spiking_cor','speed_spiking_pval','preferred_speed'] #the correlation between running speed and spiking rate
indextype='awake'

"""
per cluster get the 
- spike rate during run
- spike rate during immobility (without SWRs)
- spike rate during SWRs (0-200 ms)

- runimmo_pval (difference between spike rates during run & immobility
- runimmo_index (a score between -1 (spikes only during immobility) and 1 (spikes only during run))

"""
        
for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
        
        #Save the csv files per session 
        for cat in columnames: 
            vars()[cat+'_vector']=[]
        
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)
        Scalingfactorpath = plusmaze['maze']['shapes']['track']['shape'].pathlength/ (armlength*narms)
        ## Behavioral data (localize output)
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        
        behavior_velocity = np.hstack([behavior[FOLDER]["velocity"][:] for FOLDER in range(len(behavior))])
        behavior_velocity = abs(behavior_velocity)/Scalingfactorpath
        behavior_velocity = np.asarray( pd.Series(behavior_velocity).interpolate() )
        #behavior_velocity = fklab.signals.smooth.smooth1d(behavior_velocity,bandwidth=10, delta=1.0)

        #load trials (nlx time, specific to indextype)
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
                       
        #remove ripples from trial times (so that activity during SWRs is not counted in the speed correlations)
        if Path(save_folder+'/ripple_segments.hdf5').exists():
            with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
                test_epochs = fklab.segments.Segment( h5f['ripple_segments'][:] )
            
            subtrials = []
            for TRIAL in range(len(trials)):
                exclude = fklab.segments.Segment( np.vstack([test_epochs.intersection(trials[TRIAL]).start, test_epochs.intersection(trials[TRIAL]).start+0.200]).T ) #add 200 miliseconds, because this is the window in which PFC neurons tend to respond
                subtrials.append( trials[TRIAL].exclusive(exclude) )
            trials = fklab.segments.Segment( np.vstack(subtrials) )
            

        """ get the duration of each speed bin on the maze """
        #get the duration per speed bin (e.g. 10 seconds spent between 0 and 2 cm/s, 15 seconds spent .. etc)
        timespent = np.zeros(len(speedcats))
        time_per_cat = [[] for N in range(len(speedcats))] 
        for TRIAL in range(len(trials)):
            startrow = np.argmin(abs(behavior_time-trials.start[TRIAL]))
            endrow = np.argmin(abs(behavior_time-trials.stop[TRIAL]))
            
            speedtrial=behavior_velocity[startrow:endrow]
            timetrial = behavior_time[startrow:endrow]

            if len(speedtrial)>0:
                for sp in range(len(speedcats)): #for each speed category
                    findspeed = np.intersect1d(np.flatnonzero(speedtrial>=speedbins[sp][0]),np.flatnonzero(speedtrial<speedbins[sp][1]) )

                    timerangenlx = fklab.segments.Segment.fromindices(findspeed,timetrial) #get the segment(s) of time spent at this position in nlx time

                    if np.sum(timerangenlx.duration)>0.5: #only take into account segments of at least 0.5 second
                        
                        timespent[sp] += np.sum(timerangenlx.duration)
                        time_per_cat[sp].append( timerangenlx )

        for region in regions:

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
                    
            # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
            filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
            # load the time alignment result(s) for the AP files
            ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]
                  
            """loop through all clusters and get theta modulation score to HPC theta and PFC theta for each cluster"""
            for CLUSTER in range(len(good_clusters_id)):
                
                #initialize one score for each cluster
                runimmo_index = np.nan
                runimmo_pval  = np.nan
                
                run_rate = np.nan
                immo_rate = np.nan
                swr_rate = np.nan

                #map the spikes from this cluster to nlx time
                c = good_clusters_id[CLUSTER]
                Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                spiketimescluster = []
                for TIMEMAP in range(len(ta)):
                    index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                            np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                    tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                    spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                spiketimescluster = np.hstack(spiketimescluster)
                spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))

                #get the number of spikes per immobility and run
                spike_per_pos = np.zeros(len(speedcats))      
                runrate = []
                immorate = []                      
                for pos in range(len(speedcats)):
                    if len(time_per_cat[pos])>0:
                        temptime = fklab.segments.Segment( np.vstack( time_per_cat[pos] ) ) #the segments of time spent with this head direction
                        for SEGMENT in range(len(temptime)):
                            nspikes = int( temptime[SEGMENT].contains(spiketimescluster)[1] )
                            spike_per_pos[pos]+=nspikes
                            if speedcats[pos]=='immo':
                                immorate.append( np.divide( nspikes,temptime.duration[SEGMENT]) )
                            if speedcats[pos]=='run':
                                runrate.append( np.divide( nspikes,temptime.duration[SEGMENT]) )
                
                immo_rate = spike_per_pos[0]/timespent[0]
                run_rate = spike_per_pos[1]/timespent[1]
                runimmo_index = (run_rate - immo_rate) / (run_rate+immo_rate)
                _,_,runimmo_pval = utilities.simplestats([immorate,runrate],statstype='independent',returnstring=False)

                #also add the firing rate during the 200 ms after swrs   
                if Path(save_folder+'/ripple_segments.hdf5').exists():                   
                    swrcount = 0      
                    swr_epochs = fklab.segments.Segment( np.vstack(( test_epochs.start, test_epochs.start+0.2 )).T )
                    for SEGMENT in range(len(swr_epochs)):
                        swrcount += int( swr_epochs[SEGMENT].contains(spiketimescluster)[1] ) 
                    swr_rate = swrcount / np.sum(swr_epochs.duration)

                """ plot examples """
                if plotexamples and plotcount<40 and runimmo_pval<0.01:
                    
                    plotcount+=1
                    
                    #load the trials again to include the ripple segments for plotting
                    with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
                        originaltrials=fklab.segments.Segment(h5f['trials'][:])
                    
                    for TRIAL in range(10):

                        fig = plt.figure(dpi=400,figsize=(7.5,7.5))

                        gs = fig.add_gridspec(4,1)
                        ax1 = fig.add_subplot(gs[0:3,0])
                        ax2 = fig.add_subplot(gs[3,0])
                        
                        ax1.set_xlim(originaltrials.start[TRIAL],originaltrials.stop[TRIAL])
                        ax2.set_xlim(originaltrials.start[TRIAL],originaltrials.stop[TRIAL])
                        ax2.spines['top'].set_visible(False)
                        ax2.spines['right'].set_visible(False)
                        ax2.spines['bottom'].set_visible(False)
                        ax2.spines['left'].set_visible(False)
                        ax2.set_xticks([])
                        ax2.set_yticks([])
                        
                        #plt.figure(dpi=400,figsize=(7.5,5))
                        plt.suptitle(animal+', trial '+str(TRIAL)+', cluster '+str(CLUSTER) )
                        
                        startrow = np.argmin(abs(behavior_time-originaltrials.start[TRIAL]))
                        endrow = np.argmin(abs(behavior_time-originaltrials.stop[TRIAL]))

                        speedtrial=behavior_velocity[startrow:endrow]
                        timetrial = behavior_time[startrow:endrow]
                        
                        ax1.plot(timetrial,speedtrial,'dimgrey')
                        ax1.axhline(speedbins[0][1],color='grey',linestyle='--')
                        ax1.axhline(speedbins[1][0],color='grey',linestyle='--')
                        
                        tempspeedbins = [[0,5],[5,15],[15,100]] #also add the middle category for plotting
                        colors = ['silver','dimgrey','black']
                        for sp in range(len(tempspeedbins)): #for each speed category
                            color=colors[sp]
                            findspeed = np.intersect1d(np.flatnonzero(speedtrial>=tempspeedbins[sp][0]),np.flatnonzero(speedtrial<tempspeedbins[sp][1]) )
                            timeindex = fklab.segments.Segment.fromindices(findspeed) #,timetrial) #get the segment(s) of time spent at this position in nlx time
                            for SEGMENT in range(len(timeindex)):
                                ax1.plot( timetrial[ timeindex.start[SEGMENT]:timeindex.stop[SEGMENT]+1],speedtrial[ timeindex.start[SEGMENT]:timeindex.stop[SEGMENT]+1],color=color)
                                ax2.axvspan( timetrial[timeindex.start[SEGMENT]],timetrial[timeindex.stop[SEGMENT]],color=color,alpha=0.5)
                        findspikes = spiketimescluster[originaltrials[TRIAL].contains(spiketimescluster)[0]]
                        yspan = np.linspace(0.25,0.75,num=20)
                        for SPIKE in findspikes:
                            ax2.plot([SPIKE]*20,yspan,color='k',lw=0.5)
                        ax2.set_ylim(0,1)
                        
                        ax1.set_xlim(trials.start[TRIAL],16090)
                        ax2.set_xlim(trials.start[TRIAL],16090)
                        plt.show()

                    plt.figure(dpi=400,figsize=(2.5,5))
                    pstring = 'p<.001' if runimmo_pval<.001 else 'p='+'{0:.3f}'.format(runimmo_pval)[1:]
                    plt.title('Cluster '+str(CLUSTER)+', run/immo index: '+str(round(runimmo_index,2))+', '+pstring)
                    tempvars = [immorate,runrate]
                    for BAR in range(len(tempvars)):
                        tempmean = np.mean(tempvars[BAR])
                        tempsem = np.std(tempvars[BAR])/np.sqrt(len(tempvars[BAR]))
                        plt.bar(BAR,tempmean,yerr=tempsem,color='k',edgecolor='k',alpha=0.5)
                    plt.ylabel('Firing rate (Hz)')
                    plt.xticks(np.arange(2),['immobility','run'])
                    plt.show()
                    
                """Add the information to the right vectors"""
                vars()['runimmo_index_vector'].append( runimmo_index )
                vars()['runimmo_pval_vector'].append( runimmo_pval )
                
                vars()['run_rate_vector'].append( run_rate )
                vars()['immo_rate_vector'].append( immo_rate )
                vars()['swr_rate_vector'].append( swr_rate )

        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)
        
        print("Session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
        
    print(animal + " done")

print("running speed done")

#%% Add the cycle skipping index



indextype='awake'
plotexamples = True
plotcount = 0 #set to zero to plot the first 20 examples
columnames = ['cycle_skipping_index','cycle_skipping_pval',
              'csi_trajec','cspval_trajec','max_trajec_csi']

includeareas = ['Platform1','Arm1','Center','Platform3','Arm3'] #include start arms and center

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(1,len(params["Alldates"])):
        
        #Save the csv files per session in case there is a bug an the loop has to stop
        for cat in columnames: 
            vars()[cat+'_vector']=[]
        
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        #load the csv file of the firing properties for this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
        
        #load trials (nlx time, specific to indextype)
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
            
        """ Get the time spent in the center"""
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)
        Scalingfactorpath = plusmaze['maze']['shapes']['track']['shape'].pathlength/ (armlength*narms)
        
        ## Behavioral data (localize output)
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])
        #interpolate the xypos values so there are no NaNs
        xpos = pd.Series(xypos[:,0]).interpolate()
        ypos = pd.Series(xypos[:,1]).interpolate()
        xypos = np.vstack(( xpos.values, ypos.values )).T
        areas = utilities.get_areas(plusmaze,xypos,size=30)
        #extract the velocity
        # behavior_velocity = np.hstack([behavior[FOLDER]["velocity"][:] for FOLDER in range(len(behavior))])
        # behavior_velocity = abs(behavior_velocity)/Scalingfactorpath
        # behavior_velocity = np.asarray( pd.Series(behavior_velocity).interpolate() )
        # run_epochs = fklab.segments.Segment.fromlogical(behavior_velocity > speed_threshold,behavior_time)
        
        trajecs = [[1,2],[1,4],[3,2],[3,4]]
        trials_per_trajec = [[] for N in range(len(trajecs))]
        for TRIAL in range(len(trials)):

            startrow = np.argmin(abs(behavior_time-trials.start[TRIAL]))
            endrow = np.argmin(abs(behavior_time-trials.stop[TRIAL]))

            tempareas = np.hstack(areas[np.intersect1d(np.arange(startrow,endrow),np.argwhere(areas.astype(str)!='nan'))] )
            armnumbers = [tempareas[s][-1] for s in range(len(tempareas)) if tempareas[s][-1].isdigit()]
            armnumbers = [ int(armnumbers[0]), int(armnumbers[-1]) ] #save the first and the last armnumber (startarm and goal arm), -1 to make the index start from 0
            
            possiblearms=[[1,3],[2,4]] #startarm 1 and 3, end arm 2 and 4
            if armnumbers[0] in possiblearms[0] and armnumbers[1] in possiblearms[1]: #exclude trials where the animal went straight or back
                findtraj = int(np.flatnonzero([  trajecs[T]==armnumbers for T in range(len(trajecs)) ]))
                trials_per_trajec[findtraj].append( trials[TRIAL] )
                
        #get the segments in at the start of the maze to do the cycle skipping index analysis on
        findareas = [ any( a == includeareas ) for a in areas ]
        centersegments = fklab.segments.Segment.fromlogical( np.hstack(findareas), behavior_time )
        #include only parts during trials (if a position during rest happens to fall within a maze area, dont include it)
        centersegments = centersegments.intersection(trials[[trial for trial in range(len(trials))]])
        centersegments = centersegments.join(gap=1) #join segments together with a gap of less than 1 second       
        centersegments = centersegments[np.flatnonzero(centersegments.duration>0.5)] #only include durations of more than 0.5 s (~4 cycles)

        for region in regions:

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue

            # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
            filenr,fs_glx,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
            # load the time alignment result(s) for the AP files
            ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]
            
                    
            # if plotexamples==True and plotcount<20:
            #     #get the theta phase for each trial for plotting some examples
            #     #get the session number for each theta epoch (= just zeros for non-concatenated sessions)
            #     trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
            #     sessionnumbers = trialtimes["Session"].values if "Session" in trialtimes.keys() else np.zeros(len(trials))
            #     #then get the theta phase per time point for the hippocampal LFP
            #     theta_time,theta_filtered,raw = utilities.get_thetaphasepertrial_raw(region,params,SESSION,sessionnumbers,trials) 
                
            """loop through all clusters and get the spatial tuning score"""
            for CLUSTER in range(len(good_clusters_id)):
                
                #initialize a score for each cluster
                cycle_skipping_index = np.nan 
                pval = np.nan
                
                csi_trajec = np.nan 
                pval_trajec = np.nan
                max_trajec = np.nan
                
                #map the spikes from this cluster to nlx time
                c = good_clusters_id[CLUSTER]
                Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                spiketimescluster = []
                for TIMEMAP in range(len(ta)):
                    index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                            np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                    tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                    spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                spiketimescluster = np.hstack(spiketimescluster)
                spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))
                
                countspikes = np.sum([ centersegments[C].contains(spiketimescluster)[1] for C in range(len(centersegments)) ])
                
                if countspikes>50:
                    """get the cycle skipping index"""
                    acg, csi, stats = fklabtheta.theta_cycle_skipping(
                        spiketimescluster,
                        method="smooth",
                        kind="autocorrelation",
                        n=250,
                        randomizer = fklabtheta.local_shuffle_randomizer(0.125),
                        segments=centersegments)
                    
                    cycle_skipping_index = stats['cycle_skipping_index']
                    pval = stats['p']
                                        
                    csiT=[]
                    pvalT=[]
                    for T in range(len(trials_per_trajec)):
                        if len(trials_per_trajec[T])>0:
                            trialsT = fklab.segments.Segment( np.vstack(trials_per_trajec[T]) )
                            trajec_segments = centersegments.intersection(trialsT[[trial for trial in range(len(trialsT))]])
                            
                            """get the cycle skipping index"""
                            acg, csi, stats = fklabtheta.theta_cycle_skipping(
                                spiketimescluster,
                                method="smooth",
                                kind="autocorrelation",
                                n=250,
                                randomizer = fklabtheta.local_shuffle_randomizer(0.125),
                                segments=trajec_segments)
                            
                            csiT.append( stats['cycle_skipping_index'] )
                            pvalT.append( stats['p'] )
                            
                            #plot some examples
                            if plotexamples==True and region=='PFC' and plotcount<40 and stats['p']<0.05 and ~np.isnan(stats['cycle_skipping_index']):
                                
                                pstring = 'p<.001' if stats['p']<.001 else 'p='+'{0:.3f}'.format(stats['p'])[1:]
                                
                                #get the ripple modulation category
                                clusternr = len( vars()['max_trajec_csi_vector'] )
                                ripplemodzscore = df['awake_ripplemodulation_zscore'][clusternr]
                                ripplemodpval = df['awake_ripplemodulation_pval'][clusternr]
                                clusterlabel='n/a'
                                if ripplemodpval>=0.05:
                                    clusterlabel='SWR-unmodulated'
                                else:
                                    if ripplemodzscore>0:
                                        clusterlabel='SWR-excited'
                                    elif ripplemodzscore<0:
                                        clusterlabel='SWR-inhibited'
                                        
                                fig,ax=plt.subplots(1,2,dpi=400)
                                plt.suptitle(animal+' session '+str(SESSION)+', '+clusterlabel+', '+pstring)
                                fklab.signals.theta.plot_theta_cycle_skipping(acg, csi, stats, ax=ax[0])
                                ax[0].get_legend().remove()
                                fklab.signals.theta.plot_theta_cycle_skipping_stats(stats, ax=ax[1])
                                
                                # color = "olive" if df['region_dv'][clusternr]=="dorsal" else "steelblue"
                                # grid_centers = np.mean(acg["lags"], axis=1)
                                # mask = np.zeros(grid_centers.shape)
                                # mask[grid_centers == 0] = np.NaN
                                # #plt.plot(grid_centers,acg["autocorrelation"] + mask,color=color)
                                # plt.plot(grid_centers, csi["autocorrelation"],color=color,lw=2)
                                plt.show()
                                
                                # for TRIAL in range(len(trials)):
                                    
                                #     angles = np.angle( scipysignal.hilbert(theta_filtered[TRIAL]) )
                                #     temptime = theta_time[TRIAL]
                                    
                                #     thetasegments = fklab.segments.Segment.fromlogical(np.sign(np.diff(angles))==1,temptime) 
                                #     odds = [ thetasegments[T].contains(spiketimescluster)[1] for T in np.arange(1,len(thetasegments),2) ]
                                #     evens= [ thetasegments[T].contains(spiketimescluster)[1] for T in np.arange(0,len(thetasegments),2) ]
                                    
                                #     findevenspikes = np.intersect1d( np.flatnonzero(np.hstack(odds)>0),np.flatnonzero(np.hstack(evens)==0) )
                                #     findevenspikes = fklab.segments.Segment( np.vstack((findevenspikes,findevenspikes+1)).T )
                                #     findevenspikes = findevenspikes.join(gap=1)
                                #     if len(findevenspikes)>0:
                                #         longestsegment = np.argmax(findevenspikes.duration)
                                        
                                #         startindex = int(findevenspikes[longestsegment].start*2)-1
                                #         endindex = startindex+8
                                        
                                #         startrow = np.argmin(abs( temptime - thetasegments.start[startindex]) )
                                #         endrow = np.argmin(abs( temptime - thetasegments.start[endindex]) )
                                        
                                #         #plot
                                #         fig,ax = plt.subplots(2,1,dpi=400,figsize=(5,1))
                                #         plt.tight_layout()
                                #         #plt.suptitle(animal+' session '+str(SESSION)+', trial '+str(TRIAL)+', cluster '+str(CLUSTER))
                                        
                                #         gs = fig.add_gridspec(3,1)
                                #         ax1 = fig.add_subplot(gs[0:2,0])
                                #         ax2 = fig.add_subplot(gs[2,0])
                                        
                                #         raw_filtered = fklabfilter.apply_filter(raw[TRIAL], [0,40], fs=fs_glx)
                                #         temptheta_filtered = theta_filtered[TRIAL]*2 + np.median(raw_filtered)
                                        
                                #         ax1.plot(temptime[startrow:endrow],temptheta_filtered[startrow:endrow],'blue',lw=1)
                                #         ax1.plot(temptime[startrow:endrow],raw_filtered[startrow:endrow],'k',lw=0.5)
                                        
                                #         spiketimesclustertrial =  spiketimescluster[ trials[TRIAL].contains(spiketimescluster)[0] ]
                                #         yrange = np.linspace(0.25,0.75,num=20)
                                #         for SPIKE in spiketimesclustertrial:
                                #             ax2.plot( [SPIKE]*20, yrange, 'k')
                                #         ax2.set_ylim(0,1)
                                        
                                        
                                #         #indicate the odd cycles with a grey background
                                #         for T in np.arange(startindex,endindex,2):
                                #             for AX in range(2):
                                #                 ax1.axvspan(thetasegments.start[T],thetasegments.stop[T],color='grey',alpha=0.3)
                                #                 ax2.axvspan(thetasegments.start[T],thetasegments.stop[T],color='grey',alpha=0.3)
                                        
                                #         ax1.set_xlim(theta_time[TRIAL][startrow],theta_time[TRIAL][endrow])
                                #         ax2.set_xlim(theta_time[TRIAL][startrow],theta_time[TRIAL][endrow])
                                        
                                #         ax2.set_xticks([])
                                #         ax2.set_yticks([])
                                        
                                #         ax2.spines['top'].set_visible(False)
                                #         ax2.spines['right'].set_visible(False)
                                #         ax2.spines['bottom'].set_visible(False)
                                #         ax2.spines['left'].set_visible(False)
                                        
                                #         ax1.set_xticks([])
                                #         ax1.set_yticks([])
                                        
                                #         ax1.spines['top'].set_visible(False)
                                #         ax1.spines['right'].set_visible(False)
                                #         ax1.spines['bottom'].set_visible(False)
                                #         ax1.spines['left'].set_visible(False)
            
                                #         plt.show()       

                                plotcount+=1
                                
                    if len(csiT)>0:
                        max_trajec = np.argmax(csiT)
                        csi_trajec = np.max(csiT)
                        pval_trajec = pvalT[max_trajec]
                        
                        
                """Add the information to the right vectors"""
                #print('cluster '+str(CLUSTER)+'/'+str(len(good_clusters_id))+' done')
                vars()['cycle_skipping_index_vector'].append( cycle_skipping_index )
                vars()['cycle_skipping_pval_vector'].append( pval )
                
                vars()['max_trajec_csi_vector'].append( max_trajec )
                vars()['csi_trajec_vector'].append( csi_trajec )
                vars()['cspval_trajec_vector'].append( pval_trajec )
        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)
                            
        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")


#%% Add the quality label per cluster (good or bad)

columnames = ['quality_label'] #the correlation between running speed and spiking rate
indextype='awake'

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
        
        #Save the csv files per session 
        for cat in columnames: 
            vars()[cat+'_vector']=[]
        
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
                    
        for region in regions:

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
            
            #load trials (nlx time, specific to indextype)
            with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
                trials=fklab.segments.Segment(h5f['trials'][:])
                
            for CLUSTER in range(len(good_clusters_id)):
                
                #rate the cluster based on the isi violations rate and presence ratio
                quality_label=np.nan
                
                #map the spikes from this cluster to nlx time
                c = good_clusters_id[CLUSTER]
                Tspiketimescluster = result.time_sec( result.get_spike_time(result.get_spike_for_cluster(c)))
                spiketimescluster = []
                for TIMEMAP in range(len(ta)):
                    index = np.intersect1d(np.flatnonzero(Tspiketimescluster >= glx_recordingtimes[TIMEMAP]),
                                           np.flatnonzero(Tspiketimescluster < glx_recordingtimes[TIMEMAP + 1]) )  # find all the spikes in this timemap
                    tempspiketimes = (Tspiketimescluster[index] - glx_recordingtimes[TIMEMAP] )  # align to the beginning of this session
                    spiketimescluster.append(ta[TIMEMAP].time_map("nlx", tempspiketimes,interpolate_gap=True ) ) # map to the right neuralynx time
                spiketimescluster = np.hstack(spiketimescluster)
                spiketimescluster = np.delete(spiketimescluster, np.flatnonzero(np.isnan(spiketimescluster)))

                spiketimesclustertrial = [ spiketimescluster[ np.flatnonzero(trials[TRIAL].contains(spiketimescluster)[0]) ] for TRIAL in range(len(trials))]
                
                if len(np.hstack(spiketimesclustertrial))>0: #if there was no spiking during the trials, skip this cluster
                    spike_train = np.hstack(spiketimesclustertrial)
                    duration = np.sum(trials.duration)
                        
                    isi_violations_rate = utilities.isi_violations(spike_train, duration)
                    
                    if isi_violations_rate<0.1: # and metricsdf['presence_ratio'][CLUSTER]>0.95:
                        quality_label='good'
                    
                """Add the information to the right vectors"""
                vars()['quality_label_vector'].append( quality_label )

        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)
        
        percentgood = np.round( len(np.flatnonzero(np.hstack(vars()['quality_label_vector'])=="good")) / len(vars()['quality_label_vector']) * 100 ,2)
        print(str(len(np.flatnonzero(np.hstack(vars()['quality_label_vector'])=="good")))+' good clusters ('+str(percentgood)+'%)')
        print(animal+", session " + str(SESSION) + "/" + str(len(params["Alldates"])) + " done")
 
print("quality label done")

#%% also add the cluster ID, for easier tracking later on + add dorsal/ventral distinction + add true depth (tip depth - distance from tip)

columnames = ['cluster_id','region_dv','true_depth'] 
indextype='awake'

for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):
        
        #Save the csv files per session 
        for cat in columnames: 
            vars()[cat+'_vector']=[]
        
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
        elif not Path(file_name).exists():
            continue
                    
        for region in regions:

            # open the kilosort results from the region of interest
            if Path(folder + "/processed/spikesorting" + region).exists():
                spikesortingfolder = folder + "/processed/spikesorting" + region
                clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
                good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
                result = KiloSortResult.load(spikesortingfolder + "/params.py")
            else:
                good_clusters_id=[]
                
            #if there were no good clusters found, there is no point
            if len(good_clusters_id)==0:
                print('No good clusters found '+region)
                continue
                
            for CLUSTER in range(len(good_clusters_id)):

                #extract the dorsal/ventral region
                subregion='nan'
                truedepth = np.nan
                
                c = good_clusters_id[CLUSTER]
                depth=clusterinfo["depth"][int(np.flatnonzero(clusterinfo["id"].values==c))]
                if region=='PFC':
                    if depth in params["channames_dorsal"]:
                        subregion = 'dorsal'
                    elif depth in params["channames_ventral"]:
                        subregion = 'ventral'
                    truedepth = params["tip_PFC"] - depth
                else:
                    subregion = "HC"
                        
                """Add the information to the right vectors"""
                vars()['cluster_id_vector'].append( c )
                vars()['region_dv_vector'].append( subregion )
                vars()['true_depth_vector'].append( truedepth )
                
        #Add the vector to the csv file of this session
        for cat in columnames:
            df[cat] = np.vstack(vars()[cat+'_vector'])
        df.to_csv(file_name, encoding="utf-8", index=False)

    print(animal+" done")
 
print("cluster ID done")

#%% Finally, make 1 csv file with all the information concatenated

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

columnames = ['animal','session','region','region_dv','depth','true_depth',
'cluster_id',
'awake_ripplemodulation_mean_zscore','ITI_ripplemodulation_mean_zscore','sleep_ripplemodulation_mean_zscore',
'awake_ripplemodulation_zscore','ITI_ripplemodulation_zscore','sleep_ripplemodulation_zscore',
'awake_ripplemodulation_pval','ITI_ripplemodulation_pval','sleep_ripplemodulation_pval',
'awake_mixed_ripplemodulation_pval','ITI_mixed_ripplemodulation_pval','sleep_mixed_ripplemodulation_pval',
'awake_firingrate','ITI_firingrate','sleep_firingrate',
'firingrate_perarea','fast_interneurons',
'spatialtuning','peaklocation','spatialtuning_pval',
'headdir_index_pred','headdir_pval_pred','headdir_sh_index_pred','headdir_sh_pval_pred',
'headdir_index_allo','headdir_pval_allo','headdir_sh_index_allo','headdir_sh_pval_allo',
'headdir_index_ego','headdir_pval_ego','headdir_sh_index_ego','headdir_sh_pval_ego',
'thetaphase_mean','thetaphase_rbar','thetaphase_pval','thetaphase_pval_rayleigh',
'runimmo_index','runimmo_pval','run_rate','immo_rate','swr_rate',
'cycle_skipping_index','cycle_skipping_pval','csi_trajec','cspval_trajec','max_trajec_csi',
'quality_label']

for cat in columnames: 
    vars()[cat+'_vector']=[]
 
for animal in animals:

    # Get the parameters per animal
    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params["Alldates"])):

        folders, folder = utilities.concatenate_sessions(SESSION, params)

        #Add the vector to the csv file of this session
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        if Path(file_name).exists():
            df = pd.read_csv(file_name)
            
            for cat in columnames: 
                vars()[cat+'_vector'].append( df[cat] )
                
# alldf = pd.concat(alldf)
# newfilename = '/mnt/fk-fileserver/Project_PFC/analysis_json/AllFiringProperties.csv'      
# alldf.to_csv(newfilename, encoding="utf-8", index=False)

newfilename = 'preprocessing/AllFiringProperties.csv' 
alldf = pd.DataFrame()
for cat in columnames:
    alldf[cat] = np.hstack(vars()[cat+'_vector'])
alldf.to_csv(newfilename, encoding="utf-8", index=False)

print("concatenating done")