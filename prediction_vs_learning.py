#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 28 13:26:54 2023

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
from scipy.stats.stats import pearsonr
# #from pathlib import Path
# import scipy.stats as scistats

#from fklab.signals.time_alignment import TimeAlignment

#%% settings 

animals = ["Andy","Collin","Eric","Felix","Ignacio"]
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

indextype = 'awake'
narms = settings['narms']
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

k = 'center' #full, start, arm or center
rules = ['Allo','Cue']

#%% plot prediction and learning in one figure

RECALCULATE=False #whether to calculate from scratch (time consuming)
SAVE=False #save the results to the 'preprocessed' folder
LOAD=True #load the previously saved results from the 'preprocessed' folder

if RECALCULATE: 
    
    plotexamples = False
    
    """ this in only for tracking the durations of the segments"""
    predictioncats = ['local','nonpredictive','predictive']
    for pred in predictioncats:
        vars()['alldurations_'+pred]=[]

    for rule in rules:
        vars()['shift_'+rule]=[]
    
    for animal in animals:
    
        params = utilities.get_parameters(animal)
    
        for SESSION in range(len(params['Decodingdates_'+region])):
    
            sessionlearning=[]
            sessionpredicted=[]
    
            # Get the right folders
            date = params['Decodingdates_'+region][SESSION]
            session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
            folders, folder = utilities.concatenate_sessions(session_number, params)
            save_folder = folder+"processed/"+indextype+"/"
            
            trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
            if 'Learningcurve' not in list(trialtimes.keys()):
                continue 
    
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
                
                timebins = posterior_timebins[TRIAL].center - posterior_timebins[TRIAL].center[0]
                trialsegment = fklab.segments.Segment( np.hstack((timebins[0],timebins[-1])) )
                
                segmented_posterior = [ posteriors[TRIAL][:,posterior_segmentation[ARM]] for ARM in range(narms) ]
                summed_posterior = [ np.sum(segmented_posterior[ARM],axis=1) for ARM in range(narms) ]
                
                #get arms of the real position
                findarms = np.hstack([np.nan] * len(real_positions[TRIAL]))
                for POS in range(len(real_positions[TRIAL])):
                    pos=real_positions[TRIAL][POS]
                    if ~np.isnan(pos):
                        findarms[POS] = arm_segments_index[  int(np.flatnonzero( [ arm_segments[ARM].contains(pos)[0][0] for ARM in range(len(arm_segments)) ] )) ]
                endarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[-1]]) #the last non-nan is the end arm
                endarmindex = np.flatnonzero(findarms==endarm)[0] #the first instance of actually going in this arm
                
                
                if endarm not in goalarms:
                    endarm = np.nan # skip straight or back trials
                    decoded=np.nan
                else:
                    
                    startarmrepresentations = np.vstack([ summed_posterior[ARM][0:endarmindex] for ARM in goalarms ])
                    
                    """ stuff for the kernels based on position and speed"""
                    areastrial=[]
                    for BIN in posterior_timebins[TRIAL].center:
                        closesttime = np.argmin( abs(behavior_time-BIN) )
                        areastrial.append( areas[closesttime] )
                        
                    kernel = utilities.gkern(kernlen=endarmindex, output=k,
                                             mazeareas=np.hstack(areastrial[0:endarmindex])) #segpos=[segmented_posterior[0],segmented_posterior[1]])
                    
                    #kernel = utilities.gkern(kernlen=endarmindex,output=k,segpos=[segmented_posterior[0],segmented_posterior[1]])
                    if len(kernel)==0:
                        continue
            
                    decodedendarm = [ np.sum( startarmrepresentations[ARM]*kernel[ARM] ) for ARM in range(len(goalarms)) ]
                    decoded = goalarms[ np.argmax(decodedendarm) ]
                    
                    #for the cue-based rules, plot the illuminated arm as the south arm
                    # if 'Cue' in trialtimes['Rule'][TRIAL] and trialtimes['LightsArm'][TRIAL]==4:
        
                    #     endarm = goalarms[int(np.flatnonzero(endarm != np.hstack(goalarms)))]
                    #     decoded = goalarms[int(np.flatnonzero(decoded !=  np.hstack(goalarms)))]
                    
                    """ to get the durations of the decoded segments """
                    startarm = int(findarms[np.flatnonzero(~np.isnan(findarms))[0]])
                    notendarm = goalarms[ int(np.flatnonzero(np.hstack(goalarms)!=endarm)) ]
                    temparms =[startarm,notendarm,endarm] #local, nonpredictive,predictive
                    temprepresentations = np.vstack([ summed_posterior[ARM][0:endarmindex] for ARM in temparms ]) 

                    for A,pred in enumerate(predictioncats): #local, nonpredictive,predictive

                        prediction_segments = fklab.segments.Segment.fromlogical( temprepresentations[A]>0.5,timebins[0:endarmindex] )
                        prediction_segments = prediction_segments[np.flatnonzero(prediction_segments.duration>0)]
                        vars()['alldurations_'+pred].append( prediction_segments.duration )
                        
                sessionlearning.append( endarm )
                sessionpredicted.append( decoded )
    
            # plot learning curves and prediction curves
            movingavg_real = np.hstack( [np.nan] * len(trialtimes) )
            movingavg_dec = np.hstack( [np.nan] * len(trialtimes) )
            N=10
            for MOV in range(len(trialtimes)):
                startindx = int(MOV-N/2) if int(MOV-N/2)>0 else 0
                endindx = int(MOV+N/2) if int(MOV+N/2)<len(trialtimes) else len(trialtimes)
                
                movingavg_real[MOV] = np.nanmean(np.hstack(sessionlearning)[startindx:endindx])
                movingavg_dec[MOV] = np.nanmean(np.hstack(sessionpredicted)[startindx:endindx])
            
            currentrule = params['Allrules'][session_number]
                  
            #calculate the cross correlations between a shift of -half to half of the vector lengths 
            halflength = int(len(movingavg_real)/2)
            length = int(halflength*2)
    
            startindx_dec = np.hstack(( [0] * halflength , np.arange(1,halflength+1) ))
            startindx_real = np.flip(startindx_dec)
            endindx_dec = np.hstack(( np.arange(halflength,length), [length] * halflength ))
            endindx_real = np.flip(endindx_dec)
            
            shift = np.arange(-halflength,halflength)
            corrs = np.zeros(len(shift))
            for S in range(len(shift)):
                stat,pval = pearsonr(movingavg_real[startindx_real[S]:endindx_real[S]],movingavg_dec[startindx_dec[S]:endindx_dec[S]])
                corrs[S] = stat
            
            S = shift[ np.argmax(corrs) ]
            rule = currentrule[0:currentrule.find('-')]
            vars()['shift_'+rule].append( S )
            
            if plotexamples:
                #plot the the trial lags vs the correlation values
                plt.figure(dpi=400,figsize=(5,5))
                plt.plot(shift,corrs,'k')
                plt.plot(shift[np.argmax(corrs)],np.max(corrs),'ro')
                plt.xlabel('Lags (number of trials)')
                plt.ylabel('correlation (Pearsons r')
                plt.axvline(0,color='k',linestyle='--')
                plt.show()
                
                # plot the shifted trials
                # shape = movingavg_dec[startindx_dec[S]:endindx_dec[S]].shape[0]
                # plt.plot(np.arange(shape),movingavg_real[startindx_real[S]:endindx_real[S]],'k',label='real direction')
                # plt.plot(np.arange(shape),movingavg_dec[startindx_dec[S]:endindx_dec[S]],'b',label='predicted direction')
                
                #plot the learning curves: real and predicted
                plt.figure(dpi=400,figsize=(5,5))
                plt.title('animal: '+animal+', session '+str(SESSION)+', lag trials: '+str(shift[np.argmax(corrs)]))
                plt.plot(np.arange(len(trialtimes)),movingavg_real,'k',label='real direction')
                color='Navy' if rule=='Allo' else 'Darkorange'
                plt.plot(np.arange(len(trialtimes)),movingavg_dec,color=color,label='predicted direction')
                
                #add a little bit of offset to the ones and zeros so that the plotted lines are still fully visible
                plotalllearning = np.hstack(sessionlearning)+0.02
                plotalllearning[np.flatnonzero(plotalllearning==0.02)] -= 0.04
                plotallpredicted = np.hstack(sessionpredicted)+0.04
                plotallpredicted[np.flatnonzero(plotallpredicted==0.04)] -= 0.08
                
                plt.plot(np.arange(len(trialtimes)),plotalllearning,'ko',markersize=2)
                plt.plot(np.arange(len(trialtimes)),plotallpredicted,color=color,marker='o',linestyle='None',markersize=2)
                
                #if there was a rule switch, indicate it with a span in a different color
                differentrule = np.flatnonzero( trialtimes['Rule'].values != currentrule )
                if len(differentrule)>0:
                    color = 'grey' if 'Allo' in trialtimes['Rule'][differentrule[0]] else 'limegreen'
                    plt.axvspan(differentrule[0],differentrule[-1]+1,color=color,alpha=0.3)
                #plt.axvspan(0,10,color='grey',alpha=0.3)
                
                plt.xlabel('trials')
                plt.axhline(0.5,color='grey',linestyle='--')
                ylabel = 'probability of South arm' if 'Allo' in currentrule else 'probability of illuminated arm'
                plt.ylabel(ylabel)
                plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.11),ncol=2)
                plt.show()
    
            print(animal+' session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')

statsfolder = 'preprocessed/'
filename = statsfolder+"prediction_vs_learning.pkl" if region=='PFC' else statsfolder+"HCprediction_vs_learning.pkl"
filenamedurations = statsfolder+"prediction_durations.pkl" if region=='PFC' else statsfolder+"HCprediction_durations.pkl"

# save the obtained lists
if SAVE:
    rules = ['Allo','Cue']
    alldict=dict()
    for rule in rules:
        alldict[rule]={'shift': vars()['shift_'+rule] }
    with open(filename, "wb") as file:
        pickle.dump(alldict, file)
    
    #also save the durations of all local, nonpredictive and predictive segments
    predictioncats = ['local','nonpredictive','predictive']
    durationsdict=dict()
    for pred in predictioncats:
        durationsdict[pred]={'durations': vars()['alldurations_'+pred] }
    with open(filenamedurations, "wb") as file:
        pickle.dump(durationsdict, file)
        
# load the lists that were previously saved
if LOAD:
    rules = ['Allo','Cue']
    with open(filename, "rb") as file:
        alldict = pickle.load(file)
    for rule in rules:
        vars()['shift_'+rule] = alldict[rule]['shift']
    
    #also load the durations of all local, nonpredictive and predictive segments
    predictioncats = ['local','nonpredictive','predictive']
    with open(filenamedurations, "rb") as file:
        durationsdict = pickle.load(file)
    for pred in predictioncats:
        vars()['alldurations_'+pred] = durationsdict[pred]['durations']

#%% plot

plt.figure(dpi=400,figsize=(2.5,5))
plt.title('Shift between real and decoded direction, '+region)

rules = ['Allo','Cue']
rulelabels = ['allocentric','cue-based']
colors= ['Navy','Darkorange']

for R in range(len(rules)):
    tempvars = vars()['shift_'+rules[R]]
    
    scatter = np.array([0]) if len(tempvars)==1 else np.linspace(-0.2,0.2,num=len(tempvars))
    for SESSION in range(len(tempvars)):
        plt.plot(R+scatter[SESSION],tempvars[SESSION],color=colors[R],marker='o')

    plt.plot(scatter+R,[np.mean(tempvars)]*len(scatter),color=colors[R],alpha=0.8,lw=3)

    if len(tempvars)>1:
        M,SEM,teststr = utilities.simplestats([np.hstack(tempvars)],statstype='onesample',usetest='nonparametric',popmean=0)
        print(rules[R]+' lag in trials: '+M[0]+', '+SEM[0]+'; '+teststr)

plt.xticks(np.arange(len(rules)),rulelabels)
plt.axhline(0,color='grey',linestyle='--')
plt.ylim(-40,40)
plt.xlim(-0.3,1.3)

if savefigs:
    plt.savefig(figurefolder+'Fig_'+figurenumber+'c.svg')
plt.show()    

#print the results for both rules together
M,SEM,teststr = utilities.simplestats([np.hstack(( vars()['shift_Allo'], vars()['shift_Cue'] ))],statstype='onesample',popmean=0)
print('Overall lag in trials: '+M[0]+', '+SEM[0]+'; '+teststr)

#%% plot the durations of the local and non-local segments

plt.figure(dpi=400, figsize=(2.5, 5))
plt.title('Durations of the segments, ' + region)

predictioncats = ['local', 'nonpredictive', 'predictive']
xlabels = ['local', 'alternative', 'upcoming']

allvalues = []
descriptives = {}

print(f"\n{region} segment durations (ms)")
print(f"{'segment type':<14}{'n segments':>12}{'median':>8}{'IQR':>12}{'p95/p99':>12}{'range':>14}{'>500 ms':>9}")

for pred, label in zip(predictioncats, xlabels):
    d = np.hstack(vars()['alldurations_' + pred]) * 1000          # s -> ms
    allvalues.append(d)

    q25, med, q75, p95, p99 = np.percentile(d, [25, 50, 75, 95, 99])
    descriptives[label] = dict(n=len(d), median=med, q25=q25, q75=q75,
                               p95=p95, p99=p99, min=d.min(), max=d.max(),
                               frac_over_500ms=np.mean(d > 500))
    print(f"{label:<14}{len(d):>12,}{med:>8.0f}{f'{q25:.0f}-{q75:.0f}':>12}"
          f"{f'{p95:.0f}/{p99:.0f}':>12}{f'{d.min():.0f}-{d.max():,.0f}':>14}"
          f"{100 * np.mean(d > 500):>8.2f}%")

boxplot = plt.boxplot(allvalues)

plt.xticks([1, 2, 3], xlabels)
plt.xlim(0, len(predictioncats) + 1)
plt.ylabel('Duration (ms)')
plt.yscale('log')
plt.tick_params('x', rotation=90)
plt.show() 

        
