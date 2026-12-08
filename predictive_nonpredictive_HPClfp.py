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
import scipy.stats as scistats
import fklab.statistics.circular.circular as circstats

import warnings
warnings.filterwarnings("ignore")

""" look at the predictive and non-predictive segments in the PFC decoding and
see how they time-lock to hippocampal LFP: SWRs and theta phase """

#%% General parameters 

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

region='PFC' #region for decoded segments ('PFC' or 'HC')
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

#characteristics of predictive and non-predictive segments
predictioncats = ['local','nonpredictive','predictive']
mazeareas = ['all','start','arm','center']
possibleareas = [['Platform1','Platform3'],['Arm1','Arm3'],['Center']]

nbins_SWR = 20 #200 ms bins
range_SWR = [-2,2] #number of seconds around the segment to look for ripples

nbins_theta = 20 
range_theta = [-np.pi,np.pi]

#%% loop through all animals

RECALCULATE=False #whether to calculate from scratch (time consuming)
SAVE=False #save the results to the 'preprocessed' folder
LOAD=True #load the previously saved results from the 'preprocessed' folder

if RECALCULATE: 
    
    #histogram of SWR occurrence
    for pred in predictioncats:
        for area in mazeareas:
            vars()['SWR_histogram_'+pred+'_'+area]=[]
            vars()['theta_histogram_'+pred+'_'+area]=[]
            vars()['allthetaphase_'+pred+'_'+area]=[]
            
    for animal in animals:
    
        params = utilities.get_parameters(animal)
        
        for SESSION in range(len(params['Decodingdates_'+region])):
            
            #initialize variables for this session                   
            for pred in predictioncats:
                for area in mazeareas:
                    vars()['sessionSWR_histogram_'+pred+'_'+area]=[]
                    vars()['sessiontheta_histogram_'+pred+'_'+area]=[]
                    vars()['sessiontheta_'+pred+'_'+area]=[]
                    
            # Get the right folders
            date = params['Decodingdates_'+region][SESSION]
            session_number = int(np.flatnonzero(np.hstack(params["Alldates"])== date))
            folders, folder = utilities.concatenate_sessions(session_number, params)
            save_folder = folder+"processed/"+indextype+"/"
            
            ripple_file_name = save_folder+'/ripple_segments.hdf5'
            if not Path(ripple_file_name).exists():
                print(animal+" session "+str(SESSION)+" no SWRs found")
                continue #skip if there were no ripples / no HPC probe
            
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
    
            #load ripples (nlx time)    
            with h5py.File(save_folder+'/ripple_segments.hdf5', 'r') as h5f: 
                ripple_segments = fklab.segments.Segment( h5f['ripple_segments'][:] )
    
            """ get the theta phase of hippocampal LFP """
            HCtheta_time,HCtheta_phase = utilities.get_thetaphasepertrial('HC',params,session_number,sessionnumbers,trials) 
            HCtheta_time = np.hstack(HCtheta_time) #dont separate by trial
            HCtheta_phase = np.hstack(HCtheta_phase)
            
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
     
                for A in range(len(temparms)): #local, nonpredictive,predictive
    
                    pred = predictioncats[A]
                    prediction_segments = fklab.segments.Segment.fromlogical( startarmrepresentations[A]>0.5,timebins[0:endarmindex] )
                    prediction_segments = prediction_segments[np.flatnonzero(prediction_segments.duration>0)]
                                    
                    #for every segment check whether it occurred in the start, arm or center of the maze
                    for SEG in range(len(prediction_segments)):
                        closesttime = np.argmin( abs(behavior_time-prediction_segments.center[SEG] ))
                        findarea = np.flatnonzero( [ areas[closesttime] in possib for possib in possibleareas ] )
                        tempareas = ['all']
                        if len(findarea)==1:
                            tempareas.append( mazeareas[int(findarea)+1] )
                        
                        closestripples = ripple_segments.start - prediction_segments.start[SEG]
                        (binned_rippletime,_) = np.histogram(closestripples, bins=nbins_SWR, range=range_SWR)
                        
                        closestthetatime = np.argmin(abs(HCtheta_time - prediction_segments.start[SEG]))
                        (binned_thetaphase,_) = np.histogram(HCtheta_phase[closestthetatime], bins=nbins_theta, range=range_theta)
                        
                        for area in tempareas:
                            vars()['sessionSWR_histogram_'+pred+'_'+area].append( binned_rippletime )
                            vars()['sessiontheta_histogram_'+pred+'_'+area].append( binned_thetaphase )
                            vars()['sessiontheta_'+pred+'_'+area].append( HCtheta_phase[closestthetatime] )
                            
                            
            for pred in predictioncats:
                for area in mazeareas:
                    if len(vars()['sessionSWR_histogram_'+pred+'_'+area])>0:
                        vars()['SWR_histogram_'+pred+'_'+area].append( np.mean( vars()['sessionSWR_histogram_'+pred+'_'+area], axis=0 ) )
                        vars()['theta_histogram_'+pred+'_'+area].append( np.mean( vars()['sessiontheta_histogram_'+pred+'_'+area], axis=0 ) )
                        
                        vars()['allthetaphase_'+pred+'_'+area].append( np.vstack(vars()['sessiontheta_'+pred+'_'+area]) )
                        
            print(animal+', session '+str(SESSION)+'/'+str(len(params['Decodingdates_'+region]))+' done')      


predictioncats = ['local','nonpredictive','predictive']
mazeareas = ['all','start','arm','center']

statsfolder = 'preprocessed/'
filename = statsfolder+"prediction_HPC_LFP.pkl" if region=='PFC' else statsfolder+"HCprediction_HPC_LFP.pkl"

  
# save the obtained lists
if SAVE:

    alldict=dict()
    
    for pred in predictioncats:
        alldict[pred]={}
    
        for area in mazeareas:
           
            alldict[pred][area]={'SWR_histogram': vars()['SWR_histogram_'+pred+'_'+area],
                                 'theta_histogram': vars()['theta_histogram_'+pred+'_'+area],
                                 'allthetaphase': vars()['allthetaphase_'+pred+'_'+area] }
    
    with open(filename, "wb") as file:
        pickle.dump(alldict, file)
        
# load the lists that were previously saved
if LOAD:
    
    shufcats = ['real','shuffled']

    with open(filename, "rb") as file:
        alldict = pickle.load(file)
    
    for pred in predictioncats:
        for area in mazeareas:
            for s in shufcats:
    
                vars()['SWR_histogram_'+pred+'_'+area+'_'+s] = alldict[pred][area][s]['SWR_histogram']
                vars()['theta_histogram_'+pred+'_'+area+'_'+s] = alldict[pred][area][s]['theta_histogram']
                vars()['allthetaphase_'+pred+'_'+area+'_'+s] = alldict[pred][area][s]['allthetaphase']
            
#%% plot the SWR histograms per segment type

area = 'all'
predictioncats = ['nonpredictive','predictive']
plotvars = ['theta','SWR']
edgecolors=['saddlebrown','peru' ]#'r','g']

for plotv in plotvars:
 
    fig,ax = plt.subplots(1,2,dpi=400,figsize=(7.5,5))
    plt.suptitle(plotv+' histogram, maze area: '+area)
    plt.tight_layout()
    
    ylim=0.10 if plotv=='theta' else 0.30
    
    localhist = np.mean( vars()[plotv+'_histogram_local_'+area+'_real'],axis=0 )
    
    for P in range(len(predictioncats)):
        
        pred = predictioncats[P]
        
        tempvars = np.vstack( vars()[plotv+'_histogram_'+pred+'_'+area+'_real'] )
        #tempvars = tempvars[ np.flatnonzero(~np.isnan(tempvars)) ] #temove NaNs
        tempmean = np.mean(tempvars,axis=0)
        tempsem=np.std(tempvars)/np.sqrt(tempvars.shape[0])
        
        xtemp = np.linspace(vars()['range_'+plotv][0],vars()['range_'+plotv][1],num=vars()['nbins_'+plotv])
        ax[P].bar(xtemp,tempmean,yerr=tempsem,width=np.diff(xtemp)[0],edgecolor=edgecolors[P],color='grey',alpha=0.5)
        ax[P].set_title(pred+' segments')
        ax[P].set_ylim(0,ylim)
        # ax[P].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        
        if plotv=='theta':
            ax[P].set_xticks([-np.pi,-np.pi/2,0,np.pi/2,np.pi],['-π','-π/2','0','π/2','π'])
            
        #compare to shuffle:
        shuffledvars = np.vstack( vars()[plotv+'_histogram_'+pred+'_'+area+'_shuffled'] )
        shuffledmean = np.mean(shuffledvars,axis=0)
        shuffledsem=np.std(shuffledvars)/np.sqrt(shuffledvars.shape[0])
            
        ax[P].errorbar(xtemp,shuffledmean,yerr=shuffledsem,marker='o',color='k',alpha=0.2 )
        if plotv=='SWR':    
            #comparison of bin 0
            M,SEM,pstring = utilities.simplestats(values=[tempvars[:,10],shuffledvars[:,10]])
            #K,pval = scistats.kstest(tempmean,shuffledmean) #(tempmean,localhist)
            print(plotv+' histogram, '+predictioncats[P]+', real: '+M[0]+', '+SEM[0]+', shuffled: '+M[1]+', '+SEM[1]+', '+pstring)
        elif plotv=='theta':
            #comparison of the curve
            print('stats a bit slow')
            # U, pval = utilities.watson_u2_test(np.vstack(vars()['allthetaphase_'+pred+'_'+area+'_real']),
            #                         np.vstack(vars()['allthetaphase_'+pred+'_'+area+'_shuffled']))
            # print(plotv+' histogram, '+predictioncats[P]+', Watsons U² two-sample test: U²='+str(round(U,2))+', p='+str(round(pval,3))[1:])
    print(' ')
    
    if savefigs:
        figurepanel = 'a' if plotv=='SWR' else 'c'
        plt.savefig(figurefolder+'Fig_'+figurenumber+figurepanel+'.svg')
        
    plt.show()
        

#%% for theta phase, plot the circular uniformity

area = 'all'
predictioncats = ['nonpredictive','predictive']
plotv = 'theta'
edgecolors=['saddlebrown','peru' ] #['r','g']

statsmeasure = 'rbar' #rayleigh, rayleigh_normalized, kuiper, kappa, HR

bins = np.linspace(range_theta[0],range_theta[1],num=nbins_theta+1)
centerbins = bins[0:-1] + np.diff(bins)[0]/2
width = np.diff(bins)[0]

values=[]

allsamples = vars()['allthetaphase_'+pred+'_'+area+'_real']

for P in range(len(predictioncats)):
    
    pred = predictioncats[P]
    
    tempvars = np.vstack( vars()[plotv+'_histogram_'+pred+'_'+area+'_real'] ) #* 100
    tempmean = np.mean(tempvars,axis=0)
    pval,z = utilities.rayleigh(centerbins,tempmean)
    
    #polar plot
    plt.figure(dpi=400)
    ax = plt.subplot(projection='polar')
    ax.bar(centerbins,tempmean, fill=True, color='k',edgecolor=edgecolors[P],width=width, bottom=0.0,alpha=0.8)
    ax.set_title('Decoding '+region+', '+predictioncats[P]+', Rayleighs z: '+str(round(z,2))+'p='+str(round(pval,4)))
    ax.set_yticklabels([])
    ax.set_theta_zero_location('S')
    ax.set_ylim(0,0.08)
    
    if savefigs:
        plt.savefig(figurefolder+'Fig_'+figurenumber+'d_left_'+pred+'.svg')
        
    plt.show()
 
    #get the circular uniformity per session
    stats=[]

    for SESSION in range(len(allsamples)):
        
        sessionsamples = np.hstack( vars()['allthetaphase_'+pred+'_'+area+'_real'][SESSION] )
        
        binned_sessionsamples,_ = np.histogram(sessionsamples, bins=nbins_theta, range=range_theta)
        normalized_samples = binned_sessionsamples / np.sum(binned_sessionsamples) * 100
        
        if statsmeasure=='rayleigh':
            pval,stat = circstats.rayleigh(sessionsamples)
        elif statsmeasure=='rayleigh_normalized':    
            pval,stat = utilities.rayleigh(centerbins,normalized_samples)
        elif statsmeasure=='kuiper':
            pval,stat = circstats.kuiper(sessionsamples)
        elif statsmeasure=='kappa':    
            pval,stat = utilities.rayleigh_shuffle(sessionsamples,Nshuffle=1,test='Kappa')
        elif statsmeasure=='HR':
            pval,stat = utilities.HRtest(sessionsamples,Nshuffle=1)
        elif statsmeasure=='rbar':
            mu,stat,ci = circstats.mean(sessionsamples)
        
        stats.append( stat )
    values.append( np.hstack(stats) )  

plt.figure(dpi=400,figsize=(2.5,5))
plt.title('phase locking of predictive and non-predictive segments')
for P in range(len(predictioncats)):

    tempvars = values[P]
    tempmean = np.mean(tempvars,axis=0)
    tempsem=np.std(tempvars)/np.sqrt(len(tempvars))
    
    plt.bar(P,tempmean,yerr=tempsem,color=edgecolors[P],edgecolor='k',alpha=0.5)
    
plt.xticks(np.arange(2),predictioncats)
plt.ylim(0,0.25)
plt.ylabel(statsmeasure)
plt.show()

#print stats
Means,SEMs,teststr = utilities.simplestats(values,statstype='paired')
print('stats phase locking of predictive segments, '+region+' decoding')
print(statsmeasure+' '+predictioncats[0]+' segments: '+Means[0]+', '+SEMs[0]+', '+statsmeasure+' '+predictioncats[1]+' segments: '+Means[1]+', '+SEMs[1]+', '+teststr )
print(' ')

vars()['values_'+region] = values.copy()

#%% HPC vs mPFC

#print stats
Means,SEMs,teststr = utilities.simplestats([np.hstack(vars()['values_HC']),np.hstack(vars()['values_PFC'])],statstype='independent')
print('stats phase locking of non-local representations, HPC vs mPFC')
print('rbar hippocampus: '+Means[0]+', '+SEMs[0]+', rbar mPFC: '+Means[1]+', '+SEMs[1]+', '+teststr )
print(' ')

#%% plot the real and shuffled results for the circular uniformity of all samples

area = 'all'
predictioncats = ['nonpredictive','predictive']
plotv = 'theta'
edgecolors=['saddlebrown','peru' ]#'r','g']

bins = np.linspace(range_theta[0],range_theta[1],num=nbins_theta+1)
centerbins = bins[0:-1] + np.diff(bins)[0]/2
width = np.diff(bins)[0]

statsmeasure = 'rayleigh_normalized' #rayleigh, rayleigh_normalized, kuiper, kappa, HR

Nshuffle=1000

fig,ax = plt.subplots(1,2,sharey=True,dpi=400,figsize=(2.5,5))
plt.suptitle(region+' phase locking of predictive and non-predictive segments')

for P in range(len(predictioncats)):
    
    pred = predictioncats[P]
    
    allsamples = np.vstack( vars()['allthetaphase_'+pred+'_'+area+'_real'] )
    
    #binned_samples,_ = np.histogram(allsamples, bins=nbins_theta, range=range_theta)
    binned_samples = np.mean( vars()['theta_histogram_'+pred+'_'+area+'_real'] , axis=0)
    normalized_samples = binned_samples / np.sum(binned_samples) * 100
        
    #get the circular uniformity stat for this session
    if statsmeasure=='rayleigh':
        _,stat = circstats.rayleigh(allsamples)
    elif statsmeasure=='rayleigh_normalized':   
        _,stat = utilities.rayleigh(centerbins,normalized_samples)
    elif statsmeasure=='kuiper':
        _,stat = circstats.kuiper(allsamples)
    elif statsmeasure=='kappa':    
        stat, _, _ = scistats.vonmises.fit(allsamples)
    elif statsmeasure=='rbar':
        _,stat,_ = circstats.mean(allsamples)
            
    random_scores=[]
    for N in range(Nshuffle):
        
        #make the random samples match the way the histogram was obtained
        #for each session, add an average histogram of the length of samples from that session
        if statsmeasure=='rayleigh_normalized':
            random_samples = []
            for SESSION in range(len(vars()['allthetaphase_'+pred+'_'+area+'_real'] )):
                    
                lensamples = len(vars()['allthetaphase_'+pred+'_'+area+'_real'][SESSION]) #len(allsamples)
                random_array = 2*np.pi*np.random.rand(lensamples) - np.pi # uniformly distributed on [0,2*pi]
                
                binned_samples,_ = np.histogram(random_array, bins=nbins_theta, range=range_theta)
                random_samples.append( binned_samples / np.sum(binned_samples) * 100 )
            random_samples = np.mean( random_samples, axis=0)
        else:
            random_samples = 2*np.pi*np.random.rand(len(allsamples)) - np.pi
            
            
        if statsmeasure=='rayleigh':
            _,rs = circstats.rayleigh(random_samples)
        elif statsmeasure=='rayleigh_normalized':   
            _,rs = utilities.rayleigh(centerbins,random_samples)
        elif statsmeasure=='kuiper':
            _,rs = circstats.kuiper(random_samples)
        elif statsmeasure=='kappa':
            rs, _, _ = scistats.vonmises.fit(random_samples)
        elif statsmeasure=='rbar':
            _,rs,_ = circstats.mean(random_samples)
           
        random_scores.append( rs )

    # compute Monte-Carlo p-value
    pval = ( np.sum(random_scores>=stat) + 1. ) / (Nshuffle+1)
        
    binnedsamples,_ = np.histogram(random_scores, density=True)

    ax[P].plot(np.max(binnedsamples)/2,stat,color=edgecolors[P],markeredgecolor='k',alpha=1,marker='o',markersize=7.5)
    ax[P].hist(random_scores,color='k',alpha=0.5,density=True,edgecolor='k', orientation='horizontal')
    ax[P].set_title('p='+str(round(pval,3)))
    
    ax[P].set_xticks([np.max(binnedsamples)/2])
    ax[P].set_xticklabels([pred])
    ax[P].set_ylabel(statsmeasure)
    
    #print stats
    lowerbound= int(Nshuffle*0.025)
    upperbound=int(Nshuffle*0.975)
    CI = [ np.sort(random_scores)[lowerbound],np.sort(random_scores)[upperbound] ]
    pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
    print(pred+' segments, Rayleighs Z='+'{0:.2f}'.format(stat)+', ')
    print('shuffled population M='+'{0:.2f}'.format(np.mean(random_scores))+', CI=['+'{0:.2f}'.format(CI[0])+', '+'{0:.2f}'.format(CI[1])+'], '+pstring)
    
ax[1].yaxis.set_visible(False)
    
#plt.xticks(np.arange(2),predictioncats)
#plt.ylim(0,0.15)

if savefigs:
    plt.savefig(figurefolder+'Fig_'+figurenumber+'d_right.svg')
plt.show()
