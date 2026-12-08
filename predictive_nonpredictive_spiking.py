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
from pathlib import Path
#import fklab.signals.theta as fklabtheta
from fklab.spikes.Kilosort import KiloSortResult

#import scipy.stats as scistats
from fklab.signals.time_alignment import TimeAlignment
#from fklab.spikes.Kilosort import KiloSortResult
import scipy.stats as scistats

import warnings
warnings.filterwarnings("ignore")


#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

region='PFC' #region for decoded segments (HC or PFC)
spikeregion = 'PFC' #region of which to look at the spiking behavior (always PFC for paper analyses)
settings = utilities.get_decodingsettings(region)

figurefolder = 'figures/'
figurenumber = '5' if region=='PFC' else '6'
savefigs = True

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

arm_segments = fklab.segments.Segment( np.vstack((  [190,240], #arm 4
                                                    [70,120], #arm 2
                                                    [50,70], #center
                                                    [170,190], #center
                                                    [120,170], #arm 3
                                                    [0,50])) ) #arm 1
arm_segments_index = [0,1,2,2,3,4]

narms = len(posterior_segmentation)
goalarms =[0,1] #only look at the two end arms (index 0 and 1 in this configuration)

#parameters for ripple modulation
timebins=np.arange(-1, 0.55, 0.025)  # 25 ms bins
timebin_params=dict()
timebin_params['timebins'] = timebins
timebin_params['timebin_segments'] = fklab.segments.Segment( np.vstack(( timebins[np.arange(0,len(timebins)-1)],timebins[np.arange(1,len(timebins))] )).T )
timebin_params['postripple_window'] = np.intersect1d(np.flatnonzero(timebins > 0), np.flatnonzero(timebins <= 0.2))
timebin_params['preripple_window'] = np.intersect1d(np.flatnonzero(timebins > -1), np.flatnonzero(timebins < 0 ))
    
#characteristics of predictive and non-predictive segments
predictioncats = ['local','nonpredictive','predictive']

mazeareas = ['all','start','arm','center','startarm']
possibleareas = [['Platform1','Platform3'],['Arm1','Arm3'],['Center']]

ripplemods = ['all','excited','inhibited','unmodulated']
thetacats = ['all','phaselocked','nonphaselocked']

qualitylabel = ['all','good']

nbins_theta=40

#%% loop through all animals

RECALCULATE=False #whether to calculate from scratch (time consuming)
SAVE=False #save the results to the 'preprocessed' folder
LOAD=True #load the previously saved results from the 'preprocessed' folder

if RECALCULATE: 
    
    allclusters = pd.read_csv('preprocessed/AllFiringProperties.csv')
    
    #initialize variables
    for pred in predictioncats:
        for theta in thetacats:
            for swr in ripplemods:
                for area in mazeareas:
                    for qua in qualitylabel:
                        vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua]=[]
                        
    
    for animal in animals:
    
        params = utilities.get_parameters(animal)
        
        for SESSION in range(len(params['Decodingdates_'+region])):
                       
            #initialize variables for this session
            #prediction segments
            for pred in predictioncats:
                for area in mazeareas:
                    vars()['segments_'+pred+'_'+area]=[]
            #celltypes per subregion and swr modulation category
            for pred in predictioncats:
                for theta in thetacats:
                    for swr in ripplemods:
                        for area in mazeareas:
                            for qua in qualitylabel:
                                vars()['sessionspikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua]=[]
                    
            # Get the right folders
            date = params['Decodingdates_'+region][SESSION]
            session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
            folders, folder = utilities.concatenate_sessions(session_number, params)
            save_folder = folder+"processed/"+indextype+"/"
            
            ripple_file_name = save_folder+'/ripple_segments.hdf5'
            if not Path(ripple_file_name).exists():
                continue #only continue if there were SWRs this session (a probe in the HPC)
            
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
            #only include durations of more than 0.5 s (~4 cycles)
            centersegments = centersegments[np.flatnonzero(centersegments.duration>0.5)]
            
            """ open the spike sorting results """
            # open the kilosort results from the region of interest
            spikesortingfolder = folder + "/processed/spikesorting" + spikeregion
            clusterinfo = pd.read_csv(spikesortingfolder + "/cluster_info.tsv",sep='\t')
            good_clusters_id = clusterinfo['id'][np.flatnonzero(clusterinfo['group']=="good")].values
            result = KiloSortResult.load(spikesortingfolder + "/params.py")
                           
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
            
            # cluster properties of this session, from the combined table
            # ('session' is the index of the date in params['Alldates'])
            sessionindex = params['Alldates'].index(params['Decodingdates_'+region][SESSION])
            df = allclusters[(allclusters['animal']==animal) & (allclusters['session']==sessionindex)].reset_index(drop=True)
                                                                                                       
            if spikeregion =='PFC':
                clusterindex = np.flatnonzero( df['region'].values!="HC" ) 
            elif spikeregion=='HC':
                clusterindex = np.flatnonzero( df['region'].values=="HC" ) 
            
            pvals_swr = df['awake_ripplemodulation_pval'][clusterindex].values
            zscore_swr = df['awake_ripplemodulation_zscore'][clusterindex].values
            z_theta = df['thetaphase_pval_rayleigh'][clusterindex].values
            quallabels = df['quality_label'][clusterindex].values
                         
            clusterlabels_swr =  [['all']] * len(good_clusters_id)
            clusterlabels_theta =  [['all']] * len(good_clusters_id)
            clusterlabels_quality =  [['all']] * len(good_clusters_id)
            for CLUSTER in range(len(good_clusters_id)):
                
                if z_theta[CLUSTER]<0.05:
                    clusterlabels_theta[CLUSTER] = ['all','phaselocked']
                else:
                    clusterlabels_theta[CLUSTER]=['all','nonphaselocked']
                
                if pvals_swr[CLUSTER]>=0.05:
                    clusterlabels_swr[CLUSTER] = ['all','unmodulated']
                else:
                    if zscore_swr[CLUSTER]>0: 
                        clusterlabels_swr[CLUSTER] = ['all','excited']
                    elif zscore_swr[CLUSTER]<0:
                        clusterlabels_swr[CLUSTER] = ['all','inhibited']
                
                if quallabels[CLUSTER]=='good':
                    clusterlabels_quality[CLUSTER]=['all','good']
    
            """ get the prediction segments per category: local, predicted and nonpredicted """                  
            for TRIAL in range(len(posteriors)):
    
                if trialtimes['Response'][TRIAL]=='N' or trialtimes['Response'][TRIAL]=='B':
                    continue # skip straight or back trials
                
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
                    
                    vars()['segments_'+predictioncats[A]+'_all'].append( prediction_segments )
                    
                    #for every segment check whether it occurred in the start, arm or center of the maze
                    for SEG in range(len(prediction_segments)):
                        closesttime = np.argmin( abs(behavior_time-prediction_segments.center[SEG] ))
                        findarea = np.flatnonzero( [ areas[closesttime] in possib for possib in possibleareas ] )
                        if len(findarea)==1:
                            vars()['segments_'+predictioncats[A]+'_'+mazeareas[int(findarea)+1]].append( prediction_segments[SEG] )
                  
            """ then look at the difference in spike rates between predictive and non-predictive segments"""
            for CLUSTER in range(len(good_clusters_id)):
                
                spiketimescluster =  NLX_spiketimes[CLUSTER]
    
                for pred in predictioncats:
                    for area in mazeareas:
                            
                        if len(vars()['segments_'+pred+'_'+area])==0:
                            continue
                        
                        prediction_segments = fklab.segments.Segment(np.vstack( vars()['segments_'+pred+'_'+area] ))
                        tempspikerates =  [ int(prediction_segments[PRED].contains(spiketimescluster)[1]) / prediction_segments[PRED].duration for PRED in range(len(prediction_segments))]
    
                        zscore = (np.mean(tempspikerates) - meanscluster[CLUSTER]) / stdscluster[CLUSTER]
    
                        #the extra characteristics of this cluster (swr and theta modulation)
                        for swr in clusterlabels_swr[CLUSTER]:
                            for theta in clusterlabels_theta[CLUSTER]:
                                for qua in clusterlabels_quality[CLUSTER]:
                                    vars()['sessionspikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua].append( zscore )
    
            #at the end of looping through all clusters, average the scores for this session
            for pred in predictioncats:
                for theta in thetacats:
                    for swr in ripplemods:
                        for area in mazeareas:
                            for qua in qualitylabel:
                                if len(vars()['sessionspikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua]) ==0:
                                    vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua].append( np.nan )
                                else:
                                    vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua].append( np.nanmean(vars()['sessionspikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua]) )
                                    
            print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      

statsfolder = 'preprocessed/'
filename = statsfolder + ("predictive_spikerates.pkl" if region == 'PFC'
                          else "HCpredictive_spikerates.pkl")

# save the obtained lists
if SAVE:
    predictioncats = ['local','nonpredictive','predictive']
    mazeareas = ['all','start','arm','center']
    ripplemods = ['all','excited','inhibited','unmodulated']
    thetacats = ['all','phaselocked','nonphaselocked']
    qualitylabel = ['all','good']
    
    alldict=dict()
    
    for pred in predictioncats:
        alldict[pred]={}
    
        for theta in thetacats:
            alldict[pred][theta]={}
        
            for swr in ripplemods:
                alldict[pred][theta][swr]={}
        
                for area in mazeareas:
                    alldict[pred][theta][swr][area]={}
                    
                    for qua in qualitylabel:
    
                        alldict[pred][theta][swr][area][qua]={'spikerates': vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua] }

    with open(filename, "wb") as file:
        pickle.dump(alldict, file)
        
# load the lists that were previously saved
if LOAD:
    predictioncats = ['local','nonpredictive','predictive']
    mazeareas = ['all','start','arm','center']
    ripplemods = ['all','excited','inhibited','unmodulated']
    thetacats = ['all','phaselocked','nonphaselocked']
    qualitylabel = ['all','good']
    
    with open(filename, "rb") as file:
        alldict = pickle.load(file)
    
    for pred in predictioncats:
        for theta in thetacats:
            for swr in ripplemods:
                for area in mazeareas:
                    for qua in qualitylabel:
    
                        vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua] = alldict[pred][theta][swr][area][qua]['spikerates']

#%% plot the spike rates per segment type (predictive/nonpredictive) for SWR excited, inhibited and non-modulated cells

theta = 'all'
area = 'all'
qua = 'good'

predictioncats = ['local','nonpredictive','predictive']
predictionlabels = ['local','alternative','upcoming']
ripplemods = ['excited','inhibited','unmodulated']
edgecolors = ['k','saddlebrown','peru' ] #'r','g']
offsets = [-0.3,0,0.3]
width=0.3
    
plt.figure(dpi=400,figsize=(5,5))
plt.title('spike rates, theta modulation: '+theta+' maze area: '+area)
   
for F in range(len(predictioncats)):
    for SWR in range(len(ripplemods)):
        
        tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+theta+'_'+ripplemods[SWR]+'_'+area+'_'+qua] )
        tempvars = tempvars[ np.flatnonzero(~np.isnan(tempvars)) ] #temove NaNs
        tempmean = np.mean(tempvars)
        tempsem=np.std(tempvars)/np.sqrt(len(tempvars))
        
        if ripplemods[SWR]=='excited':
            plt.bar(F+offsets[SWR],tempmean,yerr=tempsem,width=width,color=edgecolors[F],edgecolor=edgecolors[F],alpha=0.5)
        elif ripplemods[SWR] =='inhibited':
            plt.bar(F+offsets[SWR],tempmean,yerr=tempsem,width=width,fill=False,hatch='//',edgecolor=edgecolors[F],alpha=0.5)
        elif ripplemods[SWR] =='unmodulated':
            plt.bar(F+offsets[SWR],tempmean,yerr=tempsem,width=width,fill=False,edgecolor=edgecolors[F],alpha=0.5)

plt.xticks(np.arange(len(predictioncats)),predictionlabels)
plt.ylim(-0.2,0.6)
plt.ylabel('Spike rate (z-score)')
if savefigs:
    plt.savefig(figurefolder+'Fig_'+figurenumber+'b.svg')
plt.show()

#%% SWR modulation stats

theta = 'all'
area = 'all'
qua='good'

predictioncats = ['local','nonpredictive','predictive']
ripplemods = ['excited','inhibited','unmodulated']


for pred in predictioncats:
    #SWR-modulated clusters: spike rates predictive vs non-predictive segments
    values = []
    for swr in ripplemods:
        tempvars =  np.hstack( vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua])
        tempvars[np.flatnonzero(np.isnan(tempvars))] = np.nanmedian(tempvars)
        values.append(tempvars)
    
    Means,SEMs,teststr = utilities.simplestats(values,statstype='paired')
    print('stats '+pred+' segments')
    print('z-scored firing rates of SWR-'+ripplemods[0]+' neurons: '+Means[0]+', '+SEMs[0]+', SWR-'+ripplemods[1]+' neurons: '+Means[1]+', '+SEMs[1]+', SWR-'+ripplemods[2]+' neurons: '+Means[2]+', '+SEMs[2]+', '+teststr )

#%% SWR modulation stats - test per modulation category

theta = 'all'
area = 'all'
qua='good'

predictioncats = ['nonpredictive','predictive'] #'local',
ripplemods = ['excited','inhibited','unmodulated']

for swr in ripplemods:
    
    values=[]
    for pred in predictioncats:
        tempvars = np.hstack( vars()['spikerates_'+pred+'_'+theta+'_'+swr+'_'+area+'_'+qua] )
        values.append( tempvars[np.flatnonzero(~np.isnan(tempvars))] )

    Means,SEMs,teststr = utilities.simplestats(values,statstype='paired')
    print('stats SWR-'+swr+' clusters:')
    print('z-scored firing rates during representations of alternative choice: '+Means[0]+', '+SEMs[0]+
          ', during representations of upcoming choice: '+Means[1]+', '+SEMs[1]+', '+teststr )
    #print('z-scored spiking during '+predictioncats[0]+' segments: '+Means[0]+', '+SEMs[0]+', '+predictioncats[1]+' segments: '+Means[1]+', '+SEMs[1]+', '+predictioncats[2]+' segments: '+Means[2]+', '+SEMs[2]+', '+teststr )

#%% plot the spike rates per segment type (predictive/nonpredictive) for theta phase locked and non-phaselocked clusters

swr = 'all'
area = 'all'
qua = 'good'

predictioncats = ['local','nonpredictive','predictive']
thetacats = ['phaselocked','nonphaselocked']
edgecolors = ['k','r','g']
offsets = [-0.2,0.2]
width=0.4
    
plt.figure(dpi=400,figsize=(5,5))
plt.title('spike rates, swr modulation: '+swr+' maze area: '+area)
   
for F in range(len(predictioncats)):
    for TH in range(len(thetacats)):
        
        tempvars = np.vstack( vars()['spikerates_'+predictioncats[F]+'_'+thetacats[TH]+'_'+swr+'_'+area+'_'+qua] )
        keepindex = np.intersect1d( np.flatnonzero(~np.isnan(tempvars)), np.flatnonzero(~np.isinf(tempvars)) )
        tempvars = tempvars[ keepindex ] #temove NaNs
        tempmean = np.mean(tempvars)
        tempsem=np.std(tempvars)/np.sqrt(len(tempvars))
        
        if thetacats[TH]=='phaselocked':
            plt.bar(F+offsets[TH],tempmean,yerr=tempsem,width=width,color=edgecolors[F],edgecolor=edgecolors[F],alpha=0.5)
        elif thetacats[TH] =='nonphaselocked':
            plt.bar(F+offsets[TH],tempmean,yerr=tempsem,width=width,fill=False,edgecolor=edgecolors[F],alpha=0.5)

plt.xticks(np.arange(len(predictioncats)),predictioncats)
#plt.ylim(0,0.3)
plt.ylabel('Spike rate (z-score)')
plt.show()

#%% theta phase locking stats

swr = 'all'
area = 'all'
qua='good'

predictioncats = ['local','nonpredictive','predictive']
thetacats = ['phaselocked','nonphaselocked']


for pred in predictioncats:
    #SWR-modulated clusters: spike rates predictive vs non-predictive segments
    vars1=np.vstack( vars()['spikerates_'+pred+'_'+thetacats[0]+'_'+swr+'_'+area+'_'+qua])
    keepindex = np.intersect1d( np.flatnonzero(~np.isnan(vars1)), np.flatnonzero(~np.isinf(vars1)) )
    vars1 = vars1[ keepindex ] #temove NaNs
    
    vars2=np.vstack( vars()['spikerates_'+pred+'_'+thetacats[1]+'_'+swr+'_'+area+'_'+qua] )
    keepindex = np.intersect1d( np.flatnonzero(~np.isnan(vars2)), np.flatnonzero(~np.isinf(vars2)) )
    vars2 = vars2[ keepindex ] #temove NaNs
    
    # print('stats '+pred+' segments')
    # print('spiking of '+thetacats[0]+' cells: M='+str(round(np.mean(vars1),2))+', SEM='+str(round(np.std(vars1)/np.sqrt(len(vars1)),2)) )
    # print('spiking of '+thetacats[1]+' cells: M='+str(round(np.mean(vars2),2))+', SEM='+str(round(np.std(vars1)/np.sqrt(len(vars2)),2)) )

    # stat,pval=scistats.ttest_ind( vars1,vars2 )
    # print('independent samples t-test: t('+str(len(vars1)-1)+')='+str(np.round(stat[0],2))+', p='+str(round(pval[0],3))[1:])

    Means,SEMs,teststr = utilities.simplestats([vars1,vars2],statstype='independent')
    print('stats '+pred+' segments')
    print('spiking of theta '+thetacats[0]+' clusters: '+Means[0]+', '+SEMs[0]+', spiking of theta '+thetacats[1]+' clusters: '+Means[1]+', '+SEMs[1]+', '+teststr )
