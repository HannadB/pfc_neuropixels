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

import warnings
warnings.filterwarnings("ignore")


#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

regions=['PFC','HC'] #region for decoded segments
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
labelcats = ['L','N','P','C','S','X']

#%% loop through all animals

for pred in predictioncats:
    vars()['HC_'+pred]=[]
    vars()['PFC_'+pred]=[]
 
for animal in animals:

    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params['Decodingdates_PFC'])):
                   
        # Get the right folders
        date = params['Decodingdates_PFC'][SESSION]
        
        if date not in params['Decodingdates_HC']: #only continue if there was both HPC and mPFC decoding
            continue
        
        session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
        folders, folder = utilities.concatenate_sessions(session_number, params)
        save_folder = folder+"processed/"+indextype+"/"
        
        for region in regions:
            
            #initialize segments for this region
            vars()['timepoints_'+region]=[]
                
            if region=='PFC':
                save_folder_region=folder+"processed/"+indextype+"/"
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
                notstartarm = startarms[ int(np.flatnonzero(np.hstack(startarms)!=startarm)) ]
                temparms =[startarm,notendarm,endarm,center,notstartarm] #local, nonpredictive,predictive,center,other start arm
                armlabels = ['L','N','P','C','S'] #local, nonpredictive,predictive,center, otherstartarm
                
                endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm
                summed_posterior = [ np.sum(posteriors[TRIAL][:,posterior_segmentation[ARM]],axis=1) for ARM in range(narms) ]
                startarmrepresentations = np.vstack([ summed_posterior[ARM][0:endarmindex] for ARM in temparms ])
                
                trialtimepoints = np.hstack(['X'] * endarmindex)
                for A in range(len(temparms)):
                    trialtimepoints[ startarmrepresentations[A]>0.5 ] = armlabels[A] 
                
                vars()['timepoints_'+region].append( trialtimepoints )

        for P in range(len(predictioncats)):
            
            vars()['sessionPFC_'+predictioncats[P]]=[]
            vars()['sessionHC_'+predictioncats[P]]=[]
            
            for TRIAL in range(len(vars()['timepoints_HC'])):
                
                HCtimepoints = vars()['timepoints_HC'][TRIAL][ vars()['timepoints_PFC'][TRIAL]==armlabels[P] ]
                distribution = [ np.sum(HCtimepoints==l) for l in labelcats ] 
                vars()['sessionPFC_'+predictioncats[P]].append( distribution/np.sum(distribution) )
                
                PFCtimepoints = vars()['timepoints_PFC'][TRIAL][ vars()['timepoints_HC'][TRIAL]==armlabels[P] ]
                distribution = [ np.sum(PFCtimepoints==l) for l in labelcats ] 
                vars()['sessionHC_'+predictioncats[P]].append( distribution/np.sum(distribution) )
                
            vars()['PFC_'+predictioncats[P]].append( np.nanmean(vars()['sessionPFC_'+predictioncats[P]],axis=0) )
            vars()['HC_'+predictioncats[P]].append( np.nanmean(vars()['sessionHC_'+predictioncats[P]],axis=0) )
                
        print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_PFC']))+' done')      

#%% Plot the overlap

fulllabelcats = ['local','nonpredictive','predictive'] #,'center','start arm','low']
colors= ['k','saddlebrown','peru','grey','grey','grey']


for region in regions:
    for pred in predictioncats:
        
        plt.figure(dpi=400, figsize=(2.5,5))
        plt.title(region+' '+pred)
        
        tempvars = np.vstack( vars()[region+'_'+pred] ) * 100
        tempmeans = np.nanmean(tempvars,axis=0)
        tempsems = np.nanstd(tempvars,axis=0) / np.sqrt(tempvars.shape[0])
        
        bottom=0
        for L in range(len(fulllabelcats)):
            X = L if L<3 else 3
            plt.bar(X, tempmeans[L], yerr=tempsems[L],bottom=bottom,color=colors[L],edgecolor='k',alpha=0.5)
            if L>2:
                bottom+=tempmeans[L]
                
        #plt.xticks(np.arange(4),['local','nonpredictive','predictive','other'])
        plt.xticks(np.arange(len(fulllabelcats)),fulllabelcats)
        plt.ylabel('overlap (% of time points)')
        plt.ylim(0,70)
        
        vars1 = tempvars[ ~np.isnan(tempvars[:,1]), 1]
        vars2 = tempvars[ ~np.isnan(tempvars[:,2]), 2]
        Means,SEMs,teststr = utilities.simplestats([vars1,vars2],statstype='independent')
        print('stats '+pred+' segments '+region)
        print('alternative choice: '+Means[0]+'% overlap, upcoming choice: '+Means[1]+'% overlap, '+teststr )
