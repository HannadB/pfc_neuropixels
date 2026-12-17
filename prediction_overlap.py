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
import fklab.geometry.shapes
import yaml
import h5py
from pathlib import Path
from scipy import stats
#from matplotlib_venn import venn2, venn3


import warnings
warnings.filterwarnings("ignore")


#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

figurefolder = 'figures/'
figurenumber = '4e'
savefigs = True

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

#regions=['PFC','HC'] #region for decoded segments
regions=['HC','PFC','SWR-modulated','SWR-unmodulated','SWR-excited','SWR-inhibited'] #regions for decoded segments
settings = utilities.get_decodingsettings('PFC')
settings_HC = utilities.get_decodingsettings('HC')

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
center = 2
startarms = [3,4]

#characteristics of predictive and non-predictive segments
predictioncats = ['local','nonpredictive','predictive']
labelcats = ['L','N','P','C','S','X'] #'local','nonpredictive','predictive','center','start arm','low'
mazeareas = ['all','start','arm','center']
possibleareas = [['Platform1','Platform3'],['Arm1','Arm3'],['Center']]

#%% loop through all animals

RECALCULATE=False #whether to calculate from scratch (time consuming)
SAVE=False #save the results to the 'preprocessed' folder
LOAD=True #load the previously saved results from the 'preprocessed' folder

if RECALCULATE:
    
    #initialize dataframes to compare the overlap of timepoints per session
    columnnames_twocat = ["10", "01", "11"] #(only HC, only PFC, overlap)
    columnnames_threecat = ["100", "010", "110", "001", "101", "011", "111"]
    
    for pred in predictioncats:
        for area in mazeareas:
            vars()['HC_PFC_'+pred+'_'+area]=[]
            vars()['HC_mod_unmod_'+pred+'_'+area]=[]
        
    for region in regions:
        for area in mazeareas:
            vars()['alltimepoints_'+region+'_'+area]=[]
     
    for animal in animals:
    
        params = utilities.get_parameters(animal)
        
        for SESSION in range(len(params['Decodingdates_PFC'])):
                       
            # Get the right folders
            date = params['Decodingdates_PFC'][SESSION]
            
            # if date not in params['Decodingdates_HC']: #only continue if there was both HPC and mPFC decoding
            #     continue
            
            session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
            folders, folder = utilities.concatenate_sessions(session_number, params)
            save_folder = folder+"processed/"+indextype+"/"
            
            #first check whether the decoded data is available for all regions
            checkfiles = []
            for r in regions:
                save_folder_region=folder+"processed/"+indextype+"/"+r+"/" if r=="HC" else save_folder
                filename_decodedtrials = save_folder_region+"decoded_trials_"+r+"NEW.hdf5" if "modulated" in r else save_folder_region+"decoded_trials.pkl"
                checkfiles.append( 0 if not Path(filename_decodedtrials).exists() else 1 )
            if np.sum(checkfiles)!=len(regions):
                continue #if not all regions/subregions were decoded, skip this session
            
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
            
            for region in regions:
                
                #initialize segments for this region
                for area in mazeareas:
                    vars()['timepoints_'+region+'_'+area]=[]
                    
                save_folder_region=folder+"processed/"+indextype+"/"+region+"/" if region=="HC" else save_folder
    
                """load decoded trials"""
                #load the previously saved decoded trials
                if "SWR" in region:
                    filename = save_folder_region+"decoded_trials_"+region+"NEW.hdf5" if "modulated" in region else save_folder_region+"decoded_trials_"+region+".hdf5" 
                    with h5py.File(filename, "r") as h5f:
                        posteriors = [ h5f['trial'+str(t)]["posteriors"][:] for t in range(len(h5f.keys())) ]
                        posterior_timebins = [ fklab.segments.Segment(h5f['trial'+str(t)]["posterior_timebins"][:]) for t in range(len(h5f.keys())) ]
                        real_positions = [ h5f['trial'+str(t)]["real_positions"][:] for t in range(len(h5f.keys())) ]
                else:    
                    with open(save_folder_region+"decoded_trials.pkl", "rb") as file:
                        Decoding_data= pickle.load(file)
                    posteriors = Decoding_data["posteriors"]
                    posterior_timebins = Decoding_data["posterior_timebins"]
                    real_positions = Decoding_data["real_positions"]
                
                trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
    
                """ get the labels per decoded timepoint: local, predicted and nonpredicted """                  
                for TRIAL in range(len(posteriors)):
        
                    if trialtimes['Response'][TRIAL]=='N' or trialtimes['Response'][TRIAL]=='B':
                        continue # skip straight or back trials
                    
                    timebins = posterior_timebins[TRIAL].center 
                    
                    areastrial=[]
                    for BIN in timebins:
                        closesttime = np.argmin( abs(behavior_time-BIN) )
                        areastrial.append( areas[closesttime] )
                            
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
                    notstartarm = startarms[ int(np.flatnonzero(np.hstack(startarms)!=startarm)) ]
                    temparms =[startarm,notendarm,endarm,center,notstartarm] #local, nonpredictive,predictive,center,other start arm
                    armlabels = ['L','N','P','C','S'] #local, nonpredictive,predictive,center, otherstartarm
                    
                    endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm
                    summed_posterior = [ np.sum(posteriors[TRIAL][:,posterior_segmentation[ARM]],axis=1) for ARM in range(narms) ]
                    startarmrepresentations = np.vstack([ summed_posterior[ARM][0:endarmindex] for ARM in temparms ])
                    
                    trialtimepoints_all = np.hstack(['X'] * endarmindex)
                    for A in range(len(temparms)):
                        trialtimepoints_all[ startarmrepresentations[A]>0.5 ] = armlabels[A] 
                    
                    includeareas = ['start','arm','center']
                    possibleareas = [['Platform1','Platform3'],['Arm1','Arm3'],['Center']]
                    for area,possib in zip( includeareas, possibleareas):
                        areaindex = np.flatnonzero([ TA in possib for TA in areastrial[0:endarmindex] ])
                        vars()['trialtimepoints_'+area] =  trialtimepoints_all[areaindex]
                    
                    for area in mazeareas:
                        vars()['timepoints_'+region+'_'+area].append( vars()['trialtimepoints_'+area] )
                
                #at the end of all trials, add this session to the timepoints per region and per area
                for area in mazeareas:
                    vars()["alltimepoints_"+region+'_'+area].append( np.hstack(vars()['timepoints_'+region+'_'+area]) )
             
            #calculate the overlap between timepoints
            for P,pred in enumerate(predictioncats):
                for area in mazeareas:
                
                    for r in regions:
                        vars()[r+'_'+pred] = np.hstack(vars()['timepoints_'+r+'_'+area])==labelcats[P]
                        vars()[r+'_'+pred] = vars()[r+'_'+pred].astype(int)
                    totaltimepoints = len(np.hstack(vars()['timepoints_'+r+'_'+area]))
                    
                    #compare the hippocampal timepoints with the SWR-modulated and unmodulated ones
                    labels = ['HC','SWR-modulated','SWR-unmodulated']
                    cominationvars = np.vstack(( vars()[labels[0]+'_'+pred], vars()[labels[1]+'_'+pred], vars()[labels[2]+'_'+pred]))
                    row=[] #append one row of overlapping timepoints per category for this session
                    for C in columnnames_threecat:
                        
                        findcomb = [ "".join(cominationvars[:,T].astype(str)) == C for T in range(cominationvars.shape[1]) ]
                        row.append( np.sum(findcomb) / totaltimepoints * 100 )
                    vars()['HC_mod_unmod_'+pred+'_'+area].append( np.hstack(row) )
                    
                    #do the same for HC vs PFC
                    labels = ['HC','PFC']
                    cominationvars = np.vstack(( vars()[labels[0]+'_'+pred], vars()[labels[1]+'_'+pred] ))
                    row=[] #append one row of overlapping timepoints per category for this session
                    for C in columnnames_twocat:
                        
                        findcomb = [ "".join(cominationvars[:,T].astype(str)) == C for T in range(cominationvars.shape[1]) ]
                        row.append( np.sum(findcomb) / totaltimepoints * 100 )
                    vars()['HC_PFC_'+pred+'_'+area].append( np.hstack(row) )
                
            print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_PFC']))+' done')      

predictioncats = ['local','nonpredictive','predictive']
mazeareas = ['all','start','arm','center']

statsfolder = 'preprocessed/'
filename = statsfolder+"prediction_overlap_between_regions.pkl" 

# save the obtained lists
if SAVE:

    alldict=dict()
    for pred in predictioncats:
        alldict[pred]={}
        for area in mazeareas:
            
            alldict[pred][area]={'HC_PFC': vars()['HC_PFC_'+pred+'_'+area],
                        'HC_mod_unmod': vars()['HC_mod_unmod_'+pred+'_'+area],}
        
    #also add all decoded timepoints per region
    alldict['alltimepoints']={}
    for region in regions:
        alldict['alltimepoints'][region]={}
        for area in mazeareas:
            alldict['alltimepoints'][region][area]= vars()['alltimepoints_'+region+'_'+area]
    
    with open(filename, "wb") as file:
        pickle.dump(alldict, file)
        
# load the lists that were previously saved
if LOAD:
    with open(filename, "rb") as file:
        alldict = pickle.load(file)
    
    for pred in predictioncats:
        for area in mazeareas:
            vars()['HC_PFC_'+pred+'_'+area] = alldict[pred][area]['HC_PFC']
            vars()['HC_mod_unmod_'+pred+'_'+area] = alldict[pred][area]['HC_mod_unmod']
    
    for region in regions:
        vars()['alltimepoints_'+region+'_'+area] = alldict['alltimepoints'][region][area]

          
#%% Statistical significance of the overlap

area = 'center' #all, start, arm or center

#use a different figure panel per segment category
edgecolors = ['grey','saddlebrown','peru' ]
predictioncats = ['local','nonpredictive','predictive']
variablelabels = ['L','N','P'] #how the local, nonpredictive and predictive segments are saved 
figlabels = ['local','alternative','upcoming']

#use a different x tick per moducation category
compareregions = ['PFC','SWR-modulated','SWR-unmodulated']
xlabels = ['all','mod','unmod']

n_comparisons = len(predictioncats) * len(compareregions)

def pstring(p):
    returnstring = "p=" + "{0:.3f}".format(p)[1:]
    if p>=1.0: #with the Bonferroni correction, the pvalues are sometimes larger than 1; correct to >.999
        returnstring = "p>.999"
    if p < 0.001:
        returnstring = "p<.001"
    return returnstring

# draw the circular shifts once per session, so that all decoders and categories
# use the same shuffles, independent of loop order
Nshuffle = 1000
rng = np.random.default_rng(500) # do the randomization with a fixed seed, so the shuffled values are reproducible
hc_sessions = vars()['alltimepoints_HC_'+area]
session_shifts = [rng.integers(1, len(hc), size=Nshuffle) for hc in hc_sessions]

ylims = [20,8.5,3.5]
yticks = [[0,2,4,6,8,10,12,14,16,18],
          [0,2,4,6,8],
          [0,1,2,3]]

fig,ax = plt.subplots(1,3,dpi=400,figsize=(5.2,5.8))

for P,pred in enumerate(predictioncats):

    ax[P].set_title(figlabels[P])
    label = variablelabels[P]
    print('==== timepoints: '+figlabels[P]+' ====')
    for AX, C in enumerate(compareregions):
        
        tempregion = vars()['alltimepoints_'+C+'_'+area]
        
        real, shuffled = [], []
        for hc, pfc, shifts in zip(hc_sessions, tempregion, session_shifts):
            real.append(100 * np.mean((hc == label) & (pfc == label)))
            shuffled.append(np.mean([100 * np.mean((np.roll(hc, s) == label) & (pfc == label)) for s in shifts]))
        real, shuffled = np.array(real), np.array(shuffled)
        n = len(real)
        
        
        Means,SEMs,_ = utilities.simplestats([real,shuffled],statstype=None,returnstring=False)

        """=== print stats ==="""  
        #for normal distributions use a parametric test
        if stats.shapiro(real - shuffled).pvalue >= 0.05:
            t, p = stats.ttest_rel(real, shuffled)
            corrected_p = p * n_comparisons #Bonferoni correction
            test = f"paired samples t-test: t({n - 1})={t:.2f}, {pstring(corrected_p)}"
        else: #otherwise, use a non-parametric test
            res = stats.wilcoxon(real, shuffled)
            corrected_p = res.pvalue * n_comparisons #Bonferoni correction
            test = f"Wilcoxon signed-rank test: W={res.statistic:.0f}, N={n} sessions, {pstring(corrected_p)}"

        print(
            f"{C} decoder: M={Means[0]:.2f}% of decoded time bins, SEM={SEMs[0]:.2f} "
            f"[shuffled: M={Means[1]:.2f}%, SEM={SEMs[1]:.2f}]; {test}"
        )
        print(' ')
        
        """=== plot ==="""  
        plotvars = [real,shuffled]
        colors=[edgecolors[P],'grey']
        alphas=[1,0.5]
        offsets = [-0.1,0.1]
        for RS in range(len(plotvars)):
            scatter  = np.linspace(-0.1,0.1,num=len(plotvars[RS]))
            ax[P].errorbar(AX+offsets[RS],Means[RS],yerr=SEMs[RS],color=colors[RS],alpha=alphas[RS],markeredgecolor='k',marker='o',markersize=10)
            ax[P].plot(AX+offsets[RS]+scatter,plotvars[RS],markerfacecolor=colors[RS],markeredgecolor=colors[RS],alpha=alphas[RS],marker='o',markersize=3,linestyle='None')
            
    ax[P].set_xticks(np.arange(len(xlabels)),xlabels,rotation=90)
    ax[P].set_ylim( top=ylims[P] )
    ax[P].set_yticks( yticks[P] )
    print(' ')
ax[0].set_ylabel('overlap with hippocampus (%)')

if savefigs:
    plt.savefig(figurefolder+"Fig_"+figurenumber+".svg")
    
plt.show()
