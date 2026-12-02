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
#import scipy.stats as scistats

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

#characteristics of predictive and non-predictive segments
possibleareas = [['Platform1','Platform3'],['Arm1','Arm3'],['Center']]

predictioncats = ['local','nonpredictive','predictive']
subregions = ['all','dorsal','ventral'] if spikeregion=='PFC' else ['all','HC'] #'ACC','PLC','ILC']
mazeareas = ['all','start','arm','center','startarm']
cycleskipping =['all','skipping','nonskipping']
qualitylabel = ['all','good']
learning = ['all','notlearnt','learnt']
rule=['all','allo','cue']

#%% loop through all animals

#initialize dict to store all the variables
# alldict=dict()
# for pred in predictioncats:
#     alldict[pred]={}
#     for sub in subregions:
#         alldict[pred][sub]={}
#         for area in mazeareas:
#             alldict[pred][sub][area]={}
#             for cycle in cycleskipping:
#                 alldict[pred][sub][area][cycle]={}
#                 for qua in qualitylabel:
#                     alldict[pred][sub][area][cycle][qua]={}
#                     for l in learning:
#                         alldict[pred][sub][area][cycle][qua][l]={}
#                         for r in rule:
#                             alldict[pred][sub][area][cycle][qua][l][r]={'spikerates':[],
#                                                                         'spikerates_median':[]} 
#initialize lists to store all the variables
for pred in predictioncats:
    for sub in subregions:
        for area in mazeareas:
            for cycle in cycleskipping:
                for qua in qualitylabel:
                    for l in learning:
                        for r in rule:
                            vars()['spikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r]=[]   
                            vars()['spikeratesmedian_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r]=[]                                                                                            #'spikerates_nnorm':[],
                                                                        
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
        for pred in predictioncats:
            for sub in subregions:
                for area in mazeareas:
                    for cycle in cycleskipping:
                        for qua in qualitylabel:
                            for l in learning:
                                for r in rule:
                                    vars()['sessionspikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r]=[]   
                                    #alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates']=[]
                                    #alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates_nnorm']=[]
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
        
        # #get the segments in at the start of the maze to do the cycle skipping index analysis on
        # includeareas = ['Platform1','Arm1','Center','Platform3','Arm3'] #include start arms and center
        # findareas = [ any( a == includeareas ) for a in areas ]
        # centersegments = fklab.segments.Segment.fromlogical( np.hstack(findareas), behavior_time )
        # #include only parts during trials (if a position during rest happens to fall within a maze area, dont include it)
        # centersegments = centersegments.intersection(trials[[trial for trial in range(len(trials))]])
        # #join segments together with a gap of less than 1 second
        # centersegments = centersegments.join(gap=1)
        # #only include durations of more than 0.5 s (~4 cycles)
        # centersegments = centersegments[np.flatnonzero(centersegments.duration>0.5)]
        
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
        # meanscluster=[]
        # stdscluster=[]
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
            
            # spiketimesclustertrial = [centersegments[C].contains(spiketimescluster)[1] / centersegments.duration[C] for C in range(len(centersegments)) ]
            # meanscluster.append( np.mean(spiketimesclustertrial) )
            # stdscluster.append( np.std(spiketimesclustertrial) )
        
           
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

        """ get the prediction segments per category: local, predicted and nonpredicted """                  
        for TRIAL in range(len(posteriors)):

            if trialtimes['Response'][TRIAL]=='N' or trialtimes['Response'][TRIAL]=='B':
                continue # skip straight or back trials
            
            ltrial = ['all'] #learning
            if 'Learningcurve' in list(trialtimes.keys()):
                if 'Early' in str(trialtimes['Learningcurve'][TRIAL]) or 'Middle' in str(trialtimes['Learningcurve'][TRIAL]):
                    ltrial.append( 'notlearnt' )
                elif 'Stable' in str(trialtimes['Learningcurve'][TRIAL]) or 'Reinst' in str(trialtimes['Learningcurve'][TRIAL]):
                    ltrial.append( 'learnt' )
            
            #rule
            rtrial = ['all']
            rtrial.append( 'allo' if 'Allo' in trialtimes['Rule'][TRIAL] else 'cue' )
            
            timebins = posterior_timebins[TRIAL].center 
            
            #get arms of the real position
            findarms = np.hstack([np.nan] * len(real_positions[TRIAL]))
            for POS in range(len(real_positions[TRIAL])):
                pos=real_positions[TRIAL][POS]
                if ~np.isnan(pos):
                    findarms[POS] = arm_segments_index[  int(np.flatnonzero( [ arm_segments[ARM].contains(pos)[0][0] for ARM in range(len(arm_segments)) ] )) ]
            
            startarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[0]])
            endarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[-1]])
            if endarm not in goalarms:
                print('skipped trial '+str(TRIAL))
                continue
            
            notendarm = goalarms[ int(np.flatnonzero(np.hstack(goalarms)!=endarm)) ]
            temparms =[startarm,notendarm,endarm] #local, nonpredictive,predictive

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

            for pred in predictioncats:
                for area in mazeareas:
                    for l in learning:
                        for r in rule:
                        
                            if len(vars()['segments_'+pred+'_'+area+'_'+l+'_'+r])==0:
                                continue
                            
                            prediction_segments = fklab.segments.Segment(np.vstack( vars()['segments_'+pred+'_'+area+'_'+l+'_'+r] ))
                            tempspikerates =  [ int(prediction_segments[PRED].contains(spiketimescluster)[1]) / prediction_segments[PRED].duration for PRED in range(len(prediction_segments))]
        
                            # zscore = (np.mean(tempspikerates) - meanscluster[CLUSTER]) / stdscluster[CLUSTER]
        
                            #the extra characteristics of this cluster (subregion and swr modulation)
                            for sub in clusterlabels_regions[CLUSTER]:
                                for cycle in clusterlabels_cs[CLUSTER]:
                                    for qua in clusterlabels_quality[CLUSTER]:
                                        
                                        # alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates'].append( zscore )
                                        #alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates'].append( tempspikerates )
                                        vars()['sessionspikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r].append( np.mean(tempspikerates) )
        
        #at the end of looping through all clusters, average the scores for this session
        for pred in predictioncats:
            for sub in subregions:
                for area in mazeareas:
                    for cycle in cycleskipping:
                        for qua in qualitylabel:
                            for l in learning:
                                for r in rule:
                                    if len(vars()['sessionspikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r])==0:
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates'].append( np.nan )
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates_median'].append( np.nan )
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates_nnorm'].append( np.nan )
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates_nnorm_median'].append( np.nan )
                                        
                                        vars()['spikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r].append( np.nan )
                                        vars()['spikeratesmedian_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r].append( np.nan )
                                        
                                    else:
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates'].append( np.nanmean(alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates']) )
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates_median'].append( np.nanmedian(alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates']) )
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates_nnorm'].append( np.nanmean(alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates_nnorm']) )
                                        # alldict[pred][sub][area][cycle][qua][l][r]['spikerates_nnorm_median'].append( np.nanmedian(alldict[pred][sub][area][cycle][qua][l][r]['sessionspikerates_nnorm']) )

                                        vars()['spikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r].append( np.nanmean(vars()['sessionspikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r]) )
                                        vars()['spikeratesmedian_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r].append( np.nanmedian(vars()['sessionspikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r]) )
                                        
        print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      

#%% save the obtained lists

statsfolder = '/media/hanna/B42ED3C52ED37F34/Figures/Neuropixels/'

#initialize dict to store all the variables
alldict=dict()
for pred in predictioncats:
    alldict[pred]={}
    for sub in subregions:
        alldict[pred][sub]={}
        for area in mazeareas:
            alldict[pred][sub][area]={}
            for cycle in cycleskipping:
                alldict[pred][sub][area][cycle]={}
                for qua in qualitylabel:
                    alldict[pred][sub][area][cycle][qua]={}
                    for l in learning:
                        alldict[pred][sub][area][cycle][qua][l]={}
                        for r in rule:
                            alldict[pred][sub][area][cycle][qua][l][r]={'spikerates':vars()['spikerates_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r],
                                                                        'spikeratesmedian': vars()['spikeratesmedian_'+pred+'_'+sub+'_'+area+'_'+cycle+'_'+qua+'_'+l+'_'+r]}
                                              

if region=='PFC' and spikeregion=='PFC':
    filename = statsfolder+"predictive_spikerates.pkl"
if region=='HC' and spikeregion=='HC':
    filename = statsfolder+"predictive_spikerates_HC_HC.pkl"
#other combinations possible, just need to think of a name to differentiate them
    
with open(filename, "wb") as file:
    pickle.dump(alldict, file)
        
#%% load the lists that were previously saved

statsfolder = '/media/hanna/B42ED3C52ED37F34/Figures/Neuropixels/'

if region=='PFC' and spikeregion=='PFC':
    filename = statsfolder+"predictive_spikerates.pkl"
if region=='HC' and spikeregion=='HC':
    filename = statsfolder+"predictive_spikerates_HC_HC.pkl"
    
with open(filename, "rb") as file:
    alldict = pickle.load(file)

#%% plot the spike rates per per subregion

subregions = ['dorsal','ventral'] 
predictioncats = ['local','nonpredictive','predictive']
edgecolors = ['k','saddlebrown','peru' ]
area = 'start' 
cycle = 'all'
qua='good'
r= 'all'
learning = ['notlearnt','learnt']

offsets = np.array([-0.3,0,0.3])
width=0.29
    
for l in learning:
    
    plt.figure(dpi=400,figsize=(3,5))
    plt.title('spike rates, learning: '+l+', maze area: '+area+', cycle skipping: '+cycle)
    
    for SUB in range(len(subregions)):

        for F in range(len(predictioncats)):
            
            pred = predictioncats[F]
            sub=subregions[SUB]
            
            tempvars = np.vstack( alldict[pred][sub][area][cycle][qua][l][r]['spikerates'] )
            # tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+subregions[SUB]+'_'+area+'_'+cycle+'_'+qua+'_'+l] )
            tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
            #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
            tempmean = np.mean(tempvars)
            tempsem=np.std(tempvars)/np.sqrt(len(tempvars))

            plt.bar(SUB+offsets[F],tempmean,yerr=tempsem,width=width,color=edgecolors[F],edgecolor='k',alpha=0.5)
            
    plt.xticks( np.arange(len(subregions)), subregions )
    #plt.ylim(-0.2,0.55)
    plt.ylabel('Spike rate (z-score)')
    plt.show()
    
#%% plot the spike rates for the hippocampus

sub = 'HC'
edgecolors = ['k','saddlebrown','peru' ]
areas = ['start','arm','center']
cycle = 'all'
r='all'
qua='good'
learning = ['notlearnt','learnt']

offsets = np.array([-0.3,0,0.3])
width=0.29
    
for l in learning:
    
    plt.figure(dpi=400,figsize=(3,5))
    plt.title('spike rates, learning: '+l+', maze area: '+area+', cycle skipping: '+cycle)
    
    for AREA in range(len(areas)):

        for F in range(len(predictioncats)):
       
            pred = predictioncats[F]
            area=areas[AREA]
            
            tempvars = np.vstack( alldict[pred][sub][area][cycle][qua][l][r]['spikerates'] )
            
            #tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+sub+'_'+areas[AREA]+'_'+cycle+'_'+qua+'_'+l] )
            tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
            #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
            tempmean = np.mean(tempvars)
            tempsem=np.std(tempvars)/np.sqrt(len(tempvars))

            plt.bar(AREA+offsets[F],tempmean,yerr=tempsem,width=width,color=edgecolors[F],edgecolor='k',alpha=0.5)
            
    plt.xticks( np.arange(len(areas)), areas )
    plt.ylim(-0.5,15)
    plt.ylabel('Spike rate (z-score)')
    plt.show()
    
#%% plot the spike rates cycle skipping and non-cycle skipping cells

sub = 'all' 
edgecolors = ['k','saddlebrown','peru' ]
area = 'start'
qua = 'good'
learning=['notlearnt','learnt']
cycles = ['skipping','nonskipping']

offsets = np.array([-0.3,0,0.3])
width=0.29
    
for l in learning:
    
    plt.figure(dpi=400,figsize=(3,5))
    plt.title('spike rates, learning: '+l+', maze area: '+area)
    
    for CYC in range(len(cycles)):
        
        for F in range(len(predictioncats)):
       
            pred = predictioncats[F]
            cycle=cycles[CYC]
            tempvars = np.vstack( alldict[pred][sub][area][cycle][qua][l][r]['spikerates'] )
            
            #tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+sub+'_'+area+'_'+cycles[CYC]+'_'+qua+'_'+l] )
            tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars) #impute missing values with the median of the category
            #tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
            tempmean = np.mean(tempvars)
            tempsem=np.std(tempvars)/np.sqrt(len(tempvars))

            plt.bar(CYC+offsets[F],tempmean,yerr=tempsem,width=width,color=edgecolors[F],edgecolor='k',alpha=0.5)
            
    plt.xticks( np.arange(len(cycles)), cycles )
    # if spikeregion=='PFC':
    #     plt.ylim(-0.6,1.05)
    # else:
    #     plt.ylim(-0.5,15)
    plt.ylabel('Spike rate (z-score)')
    plt.show()

#%% stats per subregion

cycle='all'
qua='good'
l = 'all' #['notlearnt','learnt']
r='all'
subregions = ['dorsal','ventral'] #'ACC','PLC','ILC']
areas = ['start','arm','center']

prediction = ['predictive','nonpredictive']

for area in areas:
    print('rule '+l)
    
    for sub in subregions:
   
        #SWR-modulated clusters: spike rates predictive vs non-predictive segments
        vars1=np.vstack( alldict[prediction[0]][sub][area][cycle][qua][l][r]['spikerates'] )
        vars2=np.vstack( alldict[prediction[1]][sub][area][cycle][qua][l][r]['spikerates'] )

        #impute missing values with the median of the category
        vars1[np.flatnonzero(np.isnan(vars1))] = np.nanmedian(vars1) 
        vars2[np.flatnonzero(np.isnan(vars2))] = np.nanmedian(vars2) 

        Means,SEMs,teststr = utilities.simplestats([np.concatenate(vars1),np.concatenate(vars2)],statstype='paired',usetest='parametric')
        print('stats subregion: '+sub)
        print('z-scored spiking during '+prediction[0]+' segments: '+Means[0]+', '+SEMs[0]+', during '+prediction[1]+' segments: '+Means[1]+', '+SEMs[1]+', '+teststr )
    print(' ')

#%% stats per maze area

cycle='all'
qua='good'
learning = ['notlearnt','learnt']
sub = 'all' #['dorsal','ventral'] #'ACC','PLC','ILC']
r='all'
areas = ['start','arm','center']

prediction = ['predictive','nonpredictive']

statstype = 'independent'

for l in learning:
    print('rule '+l)
    
    for area in areas:
   
        #SWR-modulated clusters: spike rates predictive vs non-predictive segments
        vars1=np.vstack( alldict[prediction[0]][sub][area][cycle][qua][l][r]['spikerates'] )
        vars2=np.vstack( alldict[prediction[1]][sub][area][cycle][qua][l][r]['spikerates'] )
        
        #impute missing values with the median of the category
        if statstype =='paired':
            vars1[np.flatnonzero(np.isnan(vars1))] = np.nanmedian(vars1) 
            vars2[np.flatnonzero(np.isnan(vars2))] = np.nanmedian(vars2) 
        else: #for independent samples tests, disregard NaNs
            vars1 = vars1[np.flatnonzero(~np.isnan(vars1))] 
            vars2 = vars2[np.flatnonzero(~np.isnan(vars2))] 
            
        Means,SEMs,teststr = utilities.simplestats([np.concatenate(vars1),np.concatenate(vars2)],statstype=statstype,usetest='parametric')
        print('stats '+area)
        print('z-scored spiking during '+prediction[0]+' segments: '+Means[0]+', '+SEMs[0]+', during '+prediction[1]+' segments: '+Means[1]+', '+SEMs[1]+', '+teststr )
    print(' ')
    
#%% cycle skipping stats

qua='good'
cycleskipping=['skipping','nonskipping']
sub = 'all'
r='all'
learning = ['notlearnt','learnt']
area = 'start' #['start','arm','center']

prediction = ['predictive','nonpredictive']

statstype = 'paired'

for l in learning:
    print('rule '+l)
    
    for cycle in cycleskipping:
        #SWR-modulated clusters: spike rates predictive vs non-predictive segments
        vars1=np.vstack( alldict[prediction[0]][sub][area][cycle][qua][l][r]['spikerates'] )
        vars2=np.vstack( alldict[prediction[1]][sub][area][cycle][qua][l][r]['spikerates'] )
        
        #impute missing values with the median of the category
        if statstype =='paired':
            vars1[np.flatnonzero(np.isnan(vars1))] = np.nanmedian(vars1) 
            vars2[np.flatnonzero(np.isnan(vars2))] = np.nanmedian(vars2) 
        else: #for independent samples tests, disregard NaNs
            vars1 = vars1[np.flatnonzero(~np.isnan(vars1))] 
            vars2 = vars2[np.flatnonzero(~np.isnan(vars2))] 
            
        
        Means,SEMs,teststr = utilities.simplestats([np.concatenate(vars1),np.concatenate(vars2)],statstype=statstype,usetest='parametric')
        print('stats theta '+cycle+' clusters')
        print('z-scored spiking during '+prediction[0]+' segments: '+Means[0]+', '+SEMs[0]+', during '+prediction[1]+' segments: '+Means[1]+', '+SEMs[1]+', '+teststr )
    print(' ')

#%% cycle skipping stats per maze area

qua='good'
cycleskipping=['skipping'] #,'nonskipping']
sub = 'all'
l = 'all'
r='all'
areas = ['start','arm','center']
prediction = ['predictive','nonpredictive']

statstype = 'paired'

for area in areas:
    print(area)
    
    for cycle in cycleskipping:
        #SWR-modulated clusters: spike rates predictive vs non-predictive segments
        vars1=np.vstack( alldict[prediction[0]][sub][area][cycle][qua][l][r]['spikerates'] )
        vars2=np.vstack( alldict[prediction[1]][sub][area][cycle][qua][l][r]['spikerates'] )
        
        #impute missing values with the median of the category
        if statstype =='paired':
            vars1[np.flatnonzero(np.isnan(vars1))] = np.nanmedian(vars1) 
            vars2[np.flatnonzero(np.isnan(vars2))] = np.nanmedian(vars2) 
        else: #for independent samples tests, disregard NaNs
            vars1 = vars1[np.flatnonzero(~np.isnan(vars1))] 
            vars2 = vars2[np.flatnonzero(~np.isnan(vars2))] 
            
        
        Means,SEMs,teststr = utilities.simplestats([np.concatenate(vars1),np.concatenate(vars2)],statstype=statstype,usetest='parametric')
        print('stats theta '+cycle+' clusters')
        print('z-scored spiking during '+prediction[0]+' segments: '+Means[0]+', '+SEMs[0]+', during '+prediction[1]+' segments: '+Means[1]+', '+SEMs[1]+', '+teststr )
    print(' ')


#%% plot cycle skipping pred - non-pred

offsets=[-0.25,0.25]
qua='good'
cycleskipping=['skipping','nonskipping']
sub = 'all'
r='all'
learning = ['notlearnt','learnt']
area = 'all' #['start','arm','center']
prediction = ['predictive','nonpredictive']
rule=['allo','cue']
colors=['Navy','Darkorange']

for cycle in cycleskipping:
    
    plt.figure(dpi=400,figsize=(2.5,5))
    plt.title(cycle)
    print(cycle)
    
    for L in range(len(learning)):
        
        for R in range(len(rule)):
            
            r=rule[R]
            l=learning[L]

            #SWR-modulated clusters: spike rates predictive vs non-predictive segments
            vars1=np.vstack( alldict[prediction[0]][sub][area][cycle][qua][l][r]['spikerates'] )
            vars2=np.vstack( alldict[prediction[1]][sub][area][cycle][qua][l][r]['spikerates'] )
            
            #impute missing values with the median of the category
            # vars1[np.flatnonzero(np.isnan(vars1))] = np.nanmedian(vars1) 
            # vars2[np.flatnonzero(np.isnan(vars2))] = np.nanmedian(vars2) 
            
            tempvars = vars1-vars2
            tempvars = tempvars[~np.isnan(tempvars)]
            scatter = np.linspace(offsets[0],offsets[1],num=len(tempvars))
            plt.plot(L+scatter,tempvars,color=colors[R],marker='o',linestyle='None',markersize=5,alpha=0.5)
            plt.plot(L+scatter, [np.mean(tempvars)]*len(tempvars),color=colors[R],lw=3,alpha=1)
            
            M,SEM,tteststr = utilities.simplestats([np.hstack(tempvars)])
            print(r+', rule '+l+', '+M[0]+', '+SEM[0]+', '+tteststr)
    
    print(' ')
    plt.xticks(np.arange(len(learning)),learning)
    plt.axhline(0,color='k',linestyle='--')
    #plt.ylim(-1,1.2)
    plt.xlim(-0.5,1.5)
    
#%% plot dorsal-ventral pred-nonpred

offsets=[-0.25,0.25]
qua='good'
cycle='all'
subregions = ['dorsal','ventral']
r='all'
learning = ['notlearnt','learnt']
area = 'start' #['start','arm','center']
prediction = ['predictive','nonpredictive']
rule=['allo','cue']
colors=['Navy','Darkorange']

for sub in subregions:
    
    plt.figure(dpi=400,figsize=(2.5,5))
    plt.title(sub)
    print(sub)
    for L in range(len(learning)):
        
        for R in range(len(rule)):
            
            r=rule[R]
            l=learning[L]

            #SWR-modulated clusters: spike rates predictive vs non-predictive segments
            vars1=np.vstack( alldict[prediction[0]][sub][area][cycle][qua][l][r]['spikerates'] )
            vars2=np.vstack( alldict[prediction[1]][sub][area][cycle][qua][l][r]['spikerates'] )
            
            tempvars = vars1-vars2
            tempvars = tempvars[~np.isnan(tempvars)]
            scatter = np.linspace(offsets[0],offsets[1],num=len(tempvars))
            plt.plot(L+scatter,tempvars,color=colors[R],marker='o',linestyle='None',markersize=5,alpha=0.5)
            plt.plot(L+scatter, [np.mean(tempvars)]*len(tempvars),color=colors[R],lw=3,alpha=1)
            
            #impute missing values with the median of the category
            #vars1[np.flatnonzero(np.isnan(vars1))] = np.nanmedian(vars1) 
            #vars2[np.flatnonzero(np.isnan(vars2))] = np.nanmedian(vars2) 
            #M,SEM,tteststr = utilities.simplestats([np.hstack(vars1),np.hstack(vars2)])
            M,SEM,tteststr = utilities.simplestats([np.hstack(tempvars)])
            print(r+', rule '+l+', '+M[0]+', '+SEM[0]+', '+tteststr)
            
    print(' ')
    plt.xticks(np.arange(len(learning)),learning)
    plt.axhline(0,color='k',linestyle='--')
    #plt.ylim(-1,1.2)
    plt.xlim(-0.5,1.5)