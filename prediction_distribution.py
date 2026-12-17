#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 28 10:06:31 2025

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
#import scipy.stats as scistats
from scipy import stats
from statsmodels.stats.anova import AnovaRM

import warnings
warnings.filterwarnings("ignore")

#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

region='PFC' #decoding region
settings = utilities.get_decodingsettings(region)

subregion_specific = False #whether to do the decoding from a specific subregion only
subregion = 'SWR-modulated' #'SWR-unmodulated' or 'SWR-modulated'

figurefolder = 'figures/'
figurenumber = '4d'
savefigs = True

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

subregion = region if subregion_specific==False else subregion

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


#%% Look at the distribution of non-local representations

RECALCULATE=False #whether to calculate from scratch (time consuming)
SAVE=False #save the results to the 'preprocessed' folder
LOAD=True #load the previously saved results from the 'preprocessed' folder

if RECALCULATE: 
    
    for p in performance:
        for l in learning:
            for r in rules:
                for k in kernels:
                    vars()['upcoming_'+p+'_'+l+'_'+k+'_'+r] = []
                    vars()['alternative_'+p+'_'+l+'_'+k+'_'+r] = []
    
    for animal in animals:
    
        params = utilities.get_parameters(animal)
        
        for SESSION in range(len(params['Decodingdates_'+region])):
            
            for p in performance:
                for l in learning:
                    for r in rules:
                        for k in kernels:
                            vars()['sessionupcoming'+p+'_'+l+'_'+k+'_'+r] = []
                            vars()['sessionalternative'+p+'_'+l+'_'+k+'_'+r] = []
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
            #load the previously saved decoded trials
            if subregion_specific:
                filename = save_folder_region+"decoded_trials_"+subregion+"NEW.hdf5"
            else:
                filename = save_folder_region+"decoded_trials.pkl"
            
            if not Path(filename).exists():
                print("no decoded trials "+animal+" session "+str(SESSION))
                continue
            if subregion_specific:
                with h5py.File(filename, "r") as h5f:
                    posteriors = [ h5f['trial'+str(t)]["posteriors"][:] for t in range(len(h5f.keys())) ]
                    posterior_timebins = [ fklab.segments.Segment(h5f['trial'+str(t)]["posterior_timebins"][:]) for t in range(len(h5f.keys())) ]
                    real_positions = [ h5f['trial'+str(t)]["real_positions"][:] for t in range(len(h5f.keys())) ]
            else:    
                with open(filename, "rb") as file:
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
    
                    distr_upcoming,distr_alternative = utilities.predicted_distribution(posteriors[TRIAL],endarmindex,endarm,kernel,goalarms,
                                                              posterior_segmentation,normalizeto='totaltime')
                        
                    for p in ptrial:
                        for l in ltrial:
                            for r in rtrial:
                                vars()['sessionupcoming'+p+'_'+l+'_'+k+'_'+r].append( distr_upcoming )
                                #take the median because the values below and above zero will cancel each other out
                                vars()['sessionalternative'+p+'_'+l+'_'+k+'_'+r].append( distr_alternative )
                                
            #at the end of the session, add the prediction rates for this session  
            for p in performance:
                for l in learning:
                    for r in rules:
                        for k in kernels:
                            tempvarsup = vars()['sessionupcoming'+p+'_'+l+'_'+k+'_'+r]
                            tempvarsal = vars()['sessionalternative'+p+'_'+l+'_'+k+'_'+r]
                            if len(tempvarsup)>0: #if this rule was present this session
                                
                                vars()['upcoming_'+p+'_'+l+'_'+k+'_'+r].append(  np.mean(tempvarsup,axis=0) )
                                vars()['alternative_'+p+'_'+l+'_'+k+'_'+r].append(  np.mean(tempvarsal,axis=0) )
                                
            print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      


performance = ['all','correct','incorrect']
learning=['all','notlearnt','learnt']
rules = ['all','Allo','Cue']
kernels = ['full','start','arm','center']

statsfolder = 'preprocessed/'
filename = statsfolder+"prediction_distribution.pkl" if region=='PFC' else statsfolder+"HCprediction_distribution.pkl"
if subregion_specific:
    filename = statsfolder+"prediction_distribution_"+subregion+"NEW.pkl"
    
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
               
                    alldict[p][l][r][k]={'upcoming': vars()['upcoming_'+p+'_'+l+'_'+k+'_'+r],
                                         'alternative': vars()['alternative_'+p+'_'+l+'_'+k+'_'+r] }
    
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
               
                    vars()['upcoming_'+p+'_'+l+'_'+k+'_'+r] = alldict[p][l][r][k]['upcoming']
                    vars()['alternative_'+p+'_'+l+'_'+k+'_'+r] = alldict[p][l][r][k]['alternative']

#%% plot the prediction distributions

p = 'all' #both correct and incorrect
l= 'all' #both learned and not learned
r = 'all' #both allocentric and cue-based
kernels = ['center'] # ['full','start','arm','center']

distributions=['alternative','upcoming']

for k in kernels:
    
    plt.figure(dpi=400,figsize=(10,3.125))
    plt.title('Distribution of decoded bins, '+subregion+' decoding, maze area: '+k.lower())
    edgecolors = ['saddlebrown','peru' ]
    #offsets = [[-0.3,-0.1],[0.1,0.3]]   
    xbins = [ np.arange(-11,-1), np.arange(1,11) ]

    for D,d in enumerate(distributions):

        tempvars = np.vstack(vars()[d+'_'+p+'_'+l+'_'+k+'_'+r])    
        if d=='alternative':
            tempvars=np.fliplr(tempvars) #flip the alternative distribution for visualization purposes
        
        tempmean = np.mean(tempvars,axis=0)
        tempsem = np.std(tempvars,axis=0)/np.sqrt( tempvars.shape[1] )

        plt.bar(xbins[D],tempmean,yerr=tempsem,edgecolor=edgecolors[D],color='grey',alpha=0.5,lw=3)
    
    plt.xticks([-11,-6.5,-2,1,5.5,10], ['end','arm','start','start','arm','end'])
    plt.ylabel('fraction of time')
    plt.xlabel('alternative choice                            upcoming choice')
    plt.ylim(0,0.07)
    plt.yticks([0,0.02,0.04,0.06])
    if savefigs:
        plt.savefig(figurefolder+'Fig_'+figurenumber+'_'+subregion+'.svg')
    plt.show()
    
    
#%% print stats upcoming / alternative

p = 'all' #performance; both correct and incorrect
l= 'all' #learning; both learned and not learned
r = 'all' #rule; both allocentric and cue-based
k = 'center' #at the center of the maze

alternative = np.vstack(vars()['alternative_'+p+'_'+l+'_'+k+'_'+r]) * 100 
upcoming = np.vstack(vars()['upcoming_'+p+'_'+l+'_'+k+'_'+r])  * 100

def gg_epsilon(m):
    """Greenhouse-Geisser epsilon for a sessions x levels matrix."""
    k = m.shape[1]
    centre = np.eye(k) - 1.0 / k
    s = centre @ np.cov(m, rowvar=False) @ centre
    return np.trace(s) ** 2 / ((k - 1) * np.sum(s ** 2))

def long_format(up, alt):
    n_sessions, n_bins = up.shape
    rows = [
        (s, b, cat, arr[s, b])
        for cat, arr in (("upcoming", up), ("alternative", alt))
        for s in range(n_sessions)
        for b in range(n_bins)
    ]
    return pd.DataFrame(rows, columns=["session", "bin", "category", "probability"])

n_sessions, n_bins = upcoming.shape

print(f"\n===== {subregion}: N = {n_sessions} sessions, {n_bins} maze bins =====")

table = AnovaRM(
    long_format(upcoming, alternative), "probability", "session", within=["bin", "category"]
).fit().anova_table

# epsilon per effect: bin (mean over categories), category (2 levels: 1), interaction (difference)
epsilons = {"bin": gg_epsilon((upcoming + alternative) / 2), "category": 1.0, "bin:category": gg_epsilon(upcoming - alternative)}

for effect, row in table.iterrows():
    F, df1, df2 = row["F Value"], row["Num DF"], row["Den DF"]
    eps = epsilons[effect]
    p_gg = stats.f.sf(F, eps * df1, eps * df2)
    partial_eta2 = F * df1 / (F * df1 + df2)
    print(
        f"{effect:>13}: F({int(df1)},{int(df2)}) = {F:.2f}, p = {row['Pr > F']:.4f}, "
        f"Greenhouse-Geisser epsilon = {eps:.2f}, p_GG = {p_gg:.4f}, "
        f"partial eta2 = {partial_eta2:.3f}"
    )

print("  post-hoc paired t-tests per maze bin (Bonferroni):")
for b in range(n_bins):
    t, p = stats.ttest_rel(upcoming[:, b], alternative[:, b])
    print(
        f"    bin {b}: upcoming M = {upcoming[:, b].mean():.4f}, "
        f"alternative M = {alternative[:, b].mean():.4f}, "
        f"t({n_sessions - 1}) = {t:.2f}, p_bonf = {min(1.0, p * n_bins):.4f}"
    )