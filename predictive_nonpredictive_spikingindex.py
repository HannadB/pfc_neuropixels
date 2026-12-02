#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  7 10:42:16 2023

@author: hanna
"""

# import libraries:
import numpy as np
import utilities
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import fklab.segments 
from glob import glob
import h5py
import fklab.utilities.yaml as yaml
import fklab.geometry.shapes
from pathlib import Path
# import fklab.signals.theta as fklabtheta
from fklab.spikes.Kilosort import KiloSortResult

#import scipy.stats as scistats
from fklab.signals.time_alignment import TimeAlignment
#from fklab.spikes.Kilosort import KiloSortResult
import scipy.stats as scistats

import warnings
warnings.filterwarnings("ignore")


#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

region='PFC' #region for decoded segments
spikeregion = 'PFC' #region of which to look at the spiking behavior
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

arm_segments = fklab.segments.Segment( np.vstack((  [190,240], #arm 4
                                                    [70,120], #arm 2
                                                    [50,70], #center
                                                    [170,190], #center
                                                    [120,170], #arm 3
                                                    [0,50])) ) #arm 1
arm_segments_index = [0,1,2,2,3,4]

narms = len(posterior_segmentation)
goalarms =[0,1] #only look at the two end arms (index 0 and 1 in this configuration)

mazeareas = ['all','start','arm','center','startarm']
possibleareas = [['Platform1','Platform3'],['Arm1','Arm3'],['Center']]

subregions = ['all','dorsal','ventral'] if spikeregion=='PFC' else ['all','HC'] #'ACC','PLC','ILC']
cycleskipping =['all','skipping','nonskipping']
learning = ['all','notlearnt','learnt']
rule=['all','allo','cue']
qualitylabel = ['all','good']

predictioncats=['nonpredictive','predictive']

#%% loop through all animals

#initialize variables
for sub in subregions:
    for area in mazeareas:
        for l in learning:
            for cycle in cycleskipping:
                for r in rule:
                    for qua in qualitylabel:
                        vars()['spikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]=[]
                        vars()['spikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]=[]

for animal in animals:

    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params['Decodingdates_'+region])):
        
        #initialize variables for this session
        #prediction segments
        for pred in predictioncats:
            for area in mazeareas:
                for l in learning:
                    for r in rule:
                        vars()['segments_'+pred+'_'+area+'_'+l+'_'+r]=[]
        #spikerates per subregion and swr modulation category
        for sub in subregions:
            for area in mazeareas:
                for l in learning:
                    for cycle in cycleskipping:
                        for r in rule:
                            for qua in qualitylabel:
                                vars()['sessionspikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]=[]
                                vars()['sessionspikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]=[]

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
        filenr,fs_glx,glx_recordingtimes = utilities.get_glx_info(params,region,folders)
        sessionnumbers = trialtimes['Session'].values if 'Session' in trialtimes.keys() else np.zeros(len(trialtimes)).astype(int)
        
        with h5py.File(save_folder+'/trials.hdf5', "r") as h5f:
            trials=fklab.segments.Segment(h5f['trials'][:])
    
        """ get the maze areas per position """
        ## Maze data
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
              plusmaze = yaml.unsafe_load(file)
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
        
        #get the segments in at the start of the maze to do the cycle skipping index analysis on
        includeareas = ['Platform1','Arm1','Center','Platform3','Arm3'] #include start arms and center
        findareas = [ any( a == includeareas ) for a in areas ]
        centersegments = fklab.segments.Segment.fromlogical( np.hstack(findareas), behavior_time )
        #include only parts during trials (if a position during rest happens to fall within a maze area, dont include it)
        centersegments = centersegments.intersection(trials[[trial for trial in range(len(trials))]])
        #join segments together with a gap of less than 1 second
        centersegments = centersegments.join(gap=1)
        
        """ open the spike sorting results """
        # open the kilosort results from the region of interest
        if Path(folder + "/processed/spikesorting" + region).exists():
            spikesortingfolder = folder + "/processed/spikesorting" + spikeregion
            clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
            good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
            result = KiloSortResult.load(spikesortingfolder + "/params.py")

        else:
            print('No good clusters found '+region)
            continue
                       
        # Neuropixels data - get the file nr and recording times for the AP file (used for spikesorting)
        filenr,_,glx_recordingtimes = utilities.get_glx_info(params,region=region,folders=folders,Type='ap')
        ta = [TimeAlignment.load(folder + "/processed/time_alignment_ap_"+region+".h5") for folder in folders]
        
        #map the spikes to nlx time
        NLX_spiketimes = []
        #to do the zscoring:
        meanscluster=[]
        stdscluster=[]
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
            
            NLX_spiketimes.append( spiketimescluster )
            
            spiketimesclustertrial = [centersegments[C].contains(spiketimescluster)[1] / centersegments.duration[C] for C in range(len(centersegments)) ]
            meanscluster.append( np.mean(spiketimesclustertrial) )
            stdscluster.append( np.std(spiketimesclustertrial) )
            
           
        """ get the cluster labels from the df file """  
        file_name = folder+"processed/FiringPropertiesPerCluster.csv"
        df = pd.read_csv(file_name)
        
        regionindex = np.flatnonzero( df['region'].values!="HC" ) if spikeregion=='PFC' else np.flatnonzero( df['region'].values=="HC" )
        
        pvals = df['cspval_trajec'][regionindex].values
        sbrgns = df['region_dv'][regionindex].values
        quallabels = df['quality_label'][regionindex].values
                     
        clusterlabels_cs =  [['all']] * len(good_clusters_id)
        clusterlabels_regions =  [['all']] * len(good_clusters_id)
        clusterlabels_quality =  [['all']] * len(good_clusters_id)
        for CLUSTER in range(len(good_clusters_id)):
            if pvals[CLUSTER]<0.05:
                clusterlabels_cs[CLUSTER] = ['all','skipping']
            else:
                clusterlabels_cs[CLUSTER]=['all','nonskipping']
                
            clusterlabels_regions[CLUSTER] = ['all',sbrgns[CLUSTER]]
            
            if quallabels[CLUSTER]=='good':
                clusterlabels_quality[CLUSTER]=['all','good']

        """ get the prediction segments per category: non-predictive and predictive"""                  
        for TRIAL in range(len(posteriors)):

            if trialtimes['Response'][TRIAL]=='N' or trialtimes['Response'][TRIAL]=='B':
                continue # skip straight or back trials
            
            # ltrial = ['all'] #learning
            # if 'Learningcurve' in list(trialtimes.keys()):
            #     if 'Early' in str(trialtimes['Learningcurve'][TRIAL]) or 'Middle' in str(trialtimes['Learningcurve'][TRIAL]):
            #         ltrial.append( 'notlearnt' )
            #     elif 'Stable' in str(trialtimes['Learningcurve'][TRIAL]) or 'Reinst' in str(trialtimes['Learningcurve'][TRIAL]):
            #         ltrial.append( 'learnt' )
            
            # #use performance instead of learning
            # ltrial = ['all','learnt'] if trialtimes['Response'][TRIAL]=="C" else ['all','notlearnt']
            
            #rule
            rtrial = ['all','allo'] if 'Allo' in trialtimes['Rule'][TRIAL] else ['all','cue']
            
            timebins = posterior_timebins[TRIAL].center 
            
            #get arms of the real position
            findarms = np.hstack([np.nan] * len(real_positions[TRIAL]))
            for POS in range(len(real_positions[TRIAL])):
                pos=real_positions[TRIAL][POS]
                if ~np.isnan(pos):
                    findarms[POS] = arm_segments_index[  int(np.flatnonzero( [ arm_segments[ARM].contains(pos)[0][0] for ARM in range(len(arm_segments)) ] )) ]
            
            #startarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[0]])
            endarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[-1]])
            if endarm not in goalarms:
                print('skipped trial '+str(TRIAL))
                continue
            
            ltrial = ['all','learnt'] if endarm==0 else ['all','notlearnt']
            
            notendarm = goalarms[ int(np.flatnonzero(np.hstack(goalarms)!=endarm)) ]
            temparms =[notendarm,endarm] #nonpredictive,predictive

            endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm
            summed_posterior = [ np.sum(posteriors[TRIAL][:,posterior_segmentation[ARM]],axis=1) for ARM in range(narms) ]
            startarmrepresentations = np.vstack([ summed_posterior[ARM][0:endarmindex] for ARM in temparms ])
 
            for A in range(len(temparms)):

                prediction_segments = fklab.segments.Segment.fromlogical( startarmrepresentations[A]>0.5,timebins[0:endarmindex] )
                prediction_segments = prediction_segments[np.flatnonzero(prediction_segments.duration>0)]

                #for every segment check whether it occurred in the start, arm or center of the maze
                for SEG in range(len(prediction_segments)):
                    closesttime = np.argmin( abs(behavior_time-prediction_segments.center[SEG] ))
                    findarea = np.flatnonzero( [ areas[closesttime] in possib for possib in possibleareas ] )
                    tempareas=['all']
                    if len(findarea)==1:
                        tempareas.append( mazeareas[int(findarea)+1] )
                        if mazeareas[int(findarea)+1]!='center':
                            tempareas.append( 'startarm' ) #take start and arm together as well
                    
                    for area in tempareas:
                        for l in ltrial:
                            for r in rtrial:
                                vars()['segments_'+predictioncats[A]+'_'+area+'_'+l+'_'+r].append( prediction_segments[SEG] )
              
        """ then look at the difference in spike rates between predictive and non-predictive segments"""
        for CLUSTER in range(len(good_clusters_id)):

            spiketimescluster =  NLX_spiketimes[CLUSTER]

            for area in mazeareas:
                for l in learning:
                    for r in rule:
                        #there need to be both predictive and non-predictive segments in order to compute the spiking index
                        if len(vars()['segments_nonpredictive_'+area+'_'+l+'_'+r])==0 or len(vars()['segments_predictive_'+area+'_'+l+'_'+r])==0:
                            continue
                    
                        prediction_segments = fklab.segments.Segment(np.vstack( vars()['segments_predictive_'+area+'_'+l+'_'+r] ))
                        nonprediction_segments = fklab.segments.Segment(np.vstack( vars()['segments_nonpredictive_'+area+'_'+l+'_'+r] ))
                       
                        pred_rate =  np.sum(prediction_segments.contains(spiketimescluster)[1]) / np.sum(prediction_segments.duration)
                        nonpred_rate = np.sum(nonprediction_segments.contains(spiketimescluster)[1]) / np.sum(nonprediction_segments.duration)
                        #index = pred_rate - nonpred_rate
                        
                        zscore_pred = (pred_rate - meanscluster[CLUSTER]) / stdscluster[CLUSTER]
                        zscore_nonpred = (nonpred_rate - meanscluster[CLUSTER]) / stdscluster[CLUSTER]
                        #index_norm = zscore_pred - zscore_nonpred
                        
                        #the extra characteristics of this cluster (subregion and swr modulation)
                        for sub in clusterlabels_regions[CLUSTER]:
                            for cycle in clusterlabels_cs[CLUSTER]:
                                for qua in clusterlabels_quality[CLUSTER]:
                                    vars()['sessionspikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append( zscore_pred )
                                    vars()['sessionspikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append( zscore_nonpred )
                                    #vars()['sessionspikeindexnorm_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append( index_norm )
        #at the end of looping through all clusters, average the scores for this session
        for sub in subregions:
            for area in mazeareas:
                for l in learning:
                    for cycle in cycleskipping:
                        for r in rule:
                            for qua in qualitylabel:
                                if len(vars()['sessionspikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua])==0:
                                    vars()['spikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append(np.nan)
                                else:
                                    vars()['spikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append(np.nanmean( vars()['sessionspikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]) )
                                    
                                if len(vars()['sessionspikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua])==0:
                                    vars()['spikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append(np.nan)
                                else:
                                    vars()['spikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua].append(np.nanmean( vars()['sessionspikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]) )
                                    
        print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      

#%% save the obtained lists

subregions = ['all','dorsal','ventral'] if spikeregion=='PFC' else ['all','HC'] #'ACC','PLC','ILC']
mazeareas = ['all','start','arm','center','startarm']
cycleskipping =['all','skipping','nonskipping']
qualitylabel = ['all','good']
learning = ['all','notlearnt','learnt']
rule=['all','allo','cue']

statsfolder = '/media/hanna/B42ED3C52ED37F34/Figures/Neuropixels/'
alldict=dict()
    
for sub in subregions:
    alldict[sub]={}
    for area in mazeareas:
        alldict[sub][area]={}
        for cycle in cycleskipping:
            alldict[sub][area][cycle]={}
            for qua in qualitylabel:
                alldict[sub][area][cycle][qua]={}
                for l in learning:
                    alldict[sub][area][cycle][qua][l]={}
                    for r in rule:
                        alldict[sub][area][cycle][qua][l][r]={'spikepred': vars()['spikepred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua],
                                                              'spikenonpred': vars()['spikenonpred_'+sub+'_'+area+'_'+l+'_'+cycle+'_'+r+'_'+qua]}

if region=='PFC' and spikeregion=='PFC':
    filename = statsfolder+"predictive_spikeindex.pkl"
if region=='HC' and spikeregion=='HC':
    filename = statsfolder+"predictive_spikeindex_HC_HC.pkl"
#other combinations possible, just need to think of a name to differentiate them
    
with open(filename, "wb") as file:
    pickle.dump(alldict, file)
        
#%% load the lists that were previously saved

subregions = ['all','dorsal','ventral'] if spikeregion=='PFC' else ['all','HC'] #'ACC','PLC','ILC']
mazeareas = ['all','start','arm','center','startarm']
cycleskipping =['all','skipping','nonskipping']
qualitylabel = ['all','good']
learning = ['all','notlearnt','learnt']
rule=['all','allo','cue']

statsfolder = '/media/hanna/B42ED3C52ED37F34/Figures/Neuropixels/'

if region=='PFC' and spikeregion=='PFC':
    filename = statsfolder+"predictive_spikeindex.pkl"
if region=='HC' and spikeregion=='HC':
    filename = statsfolder+"predictive_spikeindex_HC_HC.pkl"
    
with open(filename, "rb") as file:
    alldict = pickle.load(file)

for sub in subregions:
    for area in mazeareas:
        for cycle in cycleskipping:
            for qua in qualitylabel:
                for l in learning:
                    for r in rule:
                        vars()['spikepred_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r] = alldict[sub][area][cycle][qua][l][r]['spikepred']
                        vars()['spikenonpred_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r] = alldict[sub][area][cycle][qua][l][r]['spikenonpred']

#%% z-score spike rates - skipping vs nonskipping

predictioncats = ['nonpred','pred']
colors=['Navy','Darkorange']
cycles = ['nonskipping','skipping']
rule = ['allo','cue']

sub = 'dorsal' 
area = 'all'
qua = 'good'
l = 'learnt'

offsets = np.array([-0.15,0.15])
width=0.3

for cycle in cycles:
        
    plt.figure(dpi=400,figsize=(3,5))
    plt.title(cycle+', rule '+l)
        
    for F in range(len(predictioncats)):
        
        for R in range(len(rule)):
            
            r = rule[R]
            pred = predictioncats[F]
            
            tempvars = np.vstack( np.vstack(vars()['spike'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r])   )
            
            #tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+sub+'_'+area+'_'+cycles[CYC]+'_'+qua+'_'+l] )
            tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
            #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
            tempmean = np.mean(tempvars)
            tempsem=np.std(tempvars)/np.sqrt(len(tempvars))

            plt.bar(F+offsets[R],tempmean,yerr=tempsem,width=width,color=colors[R],edgecolor='k',alpha=0.5)
            
    plt.xticks( np.arange(len(predictioncats)), predictioncats )
    # if spikeregion=='PFC':
    #     plt.ylim(-0.6,1.05)
    # else:
    #     plt.ylim(-0.5,15)
    plt.ylabel('Spike rate (z-score)')
    plt.show()
    
#%% z-score spike rates - dorsal vs ventral

predictioncats = ['nonpred','pred']
colors=['Navy','Darkorange']
subregions = ['dorsal','ventral']
rule = ['allo','cue']

cycle = 'all' 
area = 'start'
qua = 'good'
l = 'learnt'

offsets = np.array([-0.15,0.15])
width=0.3

for sub in subregions:
        
    plt.figure(dpi=400,figsize=(3,5))
    plt.title(sub+', rule '+l)
        
    for F in range(len(predictioncats)):
        
        for R in range(len(rule)):
            
            r = rule[R]
            pred = predictioncats[F]
            
            tempvars = np.vstack( np.vstack(vars()['spike'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r])   )
            
            #tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+sub+'_'+area+'_'+cycles[CYC]+'_'+qua+'_'+l] )
            tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
            #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
            tempmean = np.mean(tempvars)
            tempsem=np.std(tempvars)/np.sqrt(len(tempvars))

            plt.bar(F+offsets[R],tempmean,yerr=tempsem,width=width,color=colors[R],edgecolor='k',alpha=0.5)
            
    plt.xticks( np.arange(len(predictioncats)), ['alternative','upcoming'] )
    # if spikeregion=='PFC':
    #     plt.ylim(-0.6,1.05)
    # else:
    #     plt.ylim(-0.5,15)
    plt.ylabel('Spike rate (z-score)')
    plt.show()
    
#%% z-score spike rates - dorsal vs ventral

predictioncats = ['nonpred','pred']
colors=['olive','steelblue']
subregions = ['dorsal','ventral']
rule = ['allo','cue']
learning = ['notlearnt','learnt']
areas = ['start','arm','center']

cycle = 'all' 
qua = 'good'

offsets = np.array([-0.15,0.15])
width=0.3

for r in rule:
        
    fig,ax = plt.subplots(2,1, dpi=400,figsize=(5,3),sharex=True,sharey=True)
    plt.suptitle(r+', North (-) vs South (--)')
    
    for SUB in range(len(subregions)):
        sub=subregions[SUB]
        
        for l in learning:
            
            for AREA in range(len(areas)):
                
                area= areas[AREA]
                
                tempmeans=[]
                tempsems=[]
                for pred in predictioncats:
                    tempvars = np.vstack( np.vstack(vars()['spike'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r])   )
                    #tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+sub+'_'+area+'_'+cycles[CYC]+'_'+qua+'_'+l] )
                    tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
                    #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
                    tempmeans.append( np.mean(tempvars) )
                    tempsems.append( np.std(tempvars)/np.sqrt(len(tempvars)) )
            
                linestyle='--' if l=='notlearnt' else '-'
                ax[SUB].errorbar(AREA+offsets,tempmeans,yerr=tempsems,color=colors[SUB],linestyle=linestyle,marker='o')
                ax[SUB].set_xticks( np.arange(len(areas)), areas )
            
    # if spikeregion=='PFC':
    #     plt.ylim(-0.6,1.05)
    # else:
    #     plt.ylim(-0.5,15)
    #plt.ylabel('Spike rate (z-score)')
    plt.show()
    
#%% z-score spike rates - skipping vs nonskipping

predictioncats = ['nonpred','pred']
colors=['grey','k']
cycles = ['nonskipping','skipping']
rule = ['allo','cue']
learning = ['notlearnt','learnt']
areas = ['start','arm','center']

sub = 'all' 
qua = 'good'

offsets = np.array([-0.15,0.15])
width=0.3

for r in rule:
        
    fig,ax = plt.subplots(2,1, dpi=400,figsize=(5,3),sharex=True,sharey=True)
    plt.suptitle(r+', North (-) vs South (--)')
    
    for CYC in range(len(cycles)):
        cycle=cycles[CYC]
        
        for l in learning:
            
            for AREA in range(len(areas)):
                
                area= areas[AREA]
                
                tempmeans=[]
                tempsems=[]
                for pred in predictioncats:
                    tempvars = np.vstack( np.vstack(vars()['spike'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r])   )
                    #tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+sub+'_'+area+'_'+cycles[CYC]+'_'+qua+'_'+l] )
                    tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
                    #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
                    tempmeans.append( np.mean(tempvars) )
                    tempsems.append( np.std(tempvars)/np.sqrt(len(tempvars)) )
            
                linestyle='--' if l=='notlearnt' else '-'
                ax[CYC].errorbar(AREA+offsets,tempmeans,yerr=tempsems,color=colors[CYC],linestyle=linestyle,marker='o')
                ax[CYC].set_xticks( np.arange(len(areas)), areas )
            
    # if spikeregion=='PFC':
    #     plt.ylim(-0.6,1.05)
    # else:
    #     plt.ylim(-0.5,15)
    #plt.ylabel('Spike rate (z-score)')
    plt.show()