#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 20 12:47:25 2022

@author: hanna
"""

# import libraries:
import numpy as np
import pandas as pd
import scipy.stats as scistats

import functions.utilities as utilities

import warnings
warnings.filterwarnings("ignore")

#%% Parameters
animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

filename = 'preprocessing/AllFiringProperties.csv'      
df = pd.read_csv(filename)
Dropbadclusters = True #whether to drop the clusters that didn't pass the quality metrics cutoff

# Drop bad clusters
if Dropbadclusters:
    df = df.dropna(subset=['quality_label'])
    df = df.reset_index(drop=True)

indextypes = ['awake','ITI','sleep']

# subregions = ['ACC','PLC','ILC']
# allregions = ['HC','PFC','ACC','PLC','ILC']

subregions = ['dorsal','ventral']
allregions = ['HC','PFC','dorsal','ventral']


HCindex = np.flatnonzero(df['region']=='HC')
# ACCindex = np.flatnonzero(df['region']=='ACC')
# PLCindex = np.flatnonzero(df['region']=='PLC')
# ILCindex = np.flatnonzero(df['region']=='ILC')

PFCindex = np.hstack([ np.flatnonzero(df['region_dv']==sub) for sub in subregions ])
dorsalindex = np.flatnonzero(df['region_dv']=='dorsal')
ventralindex = np.flatnonzero(df['region_dv']=='ventral')

#get the row numbers for ripple modulation (excited, inhibited, modulated, nonmodulated)
for indextype in indextypes:
    pvalname = indextype+'_ripplemodulation_pval'
    zscorename = indextype+'_ripplemodulation_zscore'
    
    
    vars()['modulatedindex_'+indextype] = np.flatnonzero( df[pvalname].values <0.05 )
    vars()['unmodulatedindex_'+indextype]  = np.flatnonzero( df[pvalname].values >=0.05 ) 
    vars()['excitedindex_'+indextype] = np.intersect1d( vars()['modulatedindex_'+indextype], 
                                       np.flatnonzero( df[zscorename].values >= 0 ) )
    vars()['inhibitedindex_'+indextype] = np.intersect1d( vars()['modulatedindex_'+indextype], 
                                         np.flatnonzero( df[zscorename].values < 0 ) )
    
    #modulated only counts when the zscore was higher than 0 or lower than 0 - no NaNs
    vars()['modulatedindex_'+indextype] = np.hstack((vars()['excitedindex_'+indextype],vars()['inhibitedindex_'+indextype] ))

#combinations of indices
modulationtypes = ['excited','inhibited','unmodulated','modulated']
for mod in modulationtypes:
    for sub in allregions:
        vars()[sub+'_'+mod] = np.intersect1d( vars()[sub+'index'], vars()[mod+'index_awake'] )
        vars()[sub+'_'+mod+'_ITI'] = np.intersect1d( vars()[sub+'index'], vars()[mod+'index_ITI'] )
        vars()[sub+'_'+mod+'_sleep'] = np.intersect1d( vars()[sub+'index'], vars()[mod+'index_sleep'] )

#%% Ripple modulation

print('*********SWR modulation ********************************')

#percentage of clusters
#find the percentage of excited, inhibited and unmodulated clusters 
negmod = np.flatnonzero(df['awake_ripplemodulation_zscore'].values<0 )
dftemp = df.copy()
dftemp['awake_ripplemodulation_pval'][negmod]=1 #temporarily change all negatively modulated significant clusters to 1
Mexcited,SEMexcited,_=utilities.getstats(dftemp,'awake_ripplemodulation_pval',index=[PFCindex],statstype='perc',threshold=['<',0.05],usetest='parametric')           

posmod = np.flatnonzero(df['awake_ripplemodulation_zscore'].values>0 )
dftemp = df.copy()
dftemp['awake_ripplemodulation_pval'][posmod]=1 #temporarily change all positively modulated significant clusters to 1
Minhibited,SEMinhibited,_=utilities.getstats(dftemp,'awake_ripplemodulation_pval',index=[PFCindex],statstype='perc',threshold=['<',0.05],usetest='parametric')           

Munmodulated,SEMunmodulated,_=utilities.getstats(df,'awake_ripplemodulation_pval',index=[PFCindex],statstype='perc',threshold=['>=',0.05],usetest='parametric')           
    
print(Mexcited[0] +'% ('+SEMexcited[0]+') of clusters in the mPFC were SWR-excited, ')
print(Minhibited[0]+'% ('+SEMinhibited[0]+') were SWR-inhibited, and the remaining ')
print(Munmodulated[0]+'% ('+SEMunmodulated[0]+') were SWR-unmodulated.')       
print(' ')

#
print('---dorsal vs ventral---')

#average modulation
print('absolute modulation:')
M,SEM,tteststr = utilities.getstats(df,'awake_ripplemodulation_mean_zscore',index=[vars()['dorsal_modulated'],vars()['ventral_modulated']],usetest='parametric',absvalues=True)
print( '(mean modulation z-score, on-maze, dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+'; '+tteststr+'; see Fig. 2d)')
M,SEM,tteststr = utilities.getstats(df,'ITI_ripplemodulation_mean_zscore',index=[vars()['dorsal_modulated_ITI'],vars()['ventral_modulated_ITI']],usetest='parametric',absvalues=True)
print( '(mean modulation z-score, rest, dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+' '+tteststr+')')
M,SEM,tteststr = utilities.getstats(df,'sleep_ripplemodulation_mean_zscore',index=[vars()['dorsal_modulated_sleep'],vars()['ventral_modulated_sleep']],usetest='parametric',absvalues=True)
print( '(mean modulation z-score, sleep, dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+' '+tteststr+'; see Fig. 2d) ')
print(' ')

#percentage of clusters
M,SEM,tteststr = utilities.getstats(df,'awake_ripplemodulation_pval',index=[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05],usetest='parametric')
print( '(percent of clusters, on-maze, dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+'; '+tteststr+')')
M,SEM,tteststr = utilities.getstats(df,'ITI_ripplemodulation_pval',index=[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05],usetest='parametric') 
print( '(percent of clusters, rest, dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+' '+tteststr+')')
M,SEM,tteststr = utilities.getstats(df,'sleep_ripplemodulation_pval',index=[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05],usetest='parametric')  
print( '(percent of clusters, sleep, dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+' '+tteststr+') ')
print(' ')

#%
print('---sleep vs wake---')

#percentage of clusters
M,SEM,tteststr = utilities.getstats_paired(df,['awake_ripplemodulation_pval','ITI_ripplemodulation_pval','sleep_ripplemodulation_pval'],index=PFCindex,statstype='perc',threshold=['<',0.05],usetest='parametric')
print( 'During the period of post-learning sleep, the percentage of clusters that was modulated by SWRs was higher ')
print( '('+M[2]+', '+SEM[2]+') than during the periods on the maze ') 
print( '('+M[0]+', '+SEM[0]+') and rest periods in between trials ')
print( '('+M[1]+', '+SEM[1]+', '+tteststr+'; Fig. 2c). ')   
print(' ')

#average modulation
M,SEM,tteststr = utilities.getstats_paired(df,['awake_ripplemodulation_mean_zscore','ITI_ripplemodulation_mean_zscore','sleep_ripplemodulation_mean_zscore'],index=vars()['PFC_modulated'],statstype='mean',absvalues=True,usetest='parametric')  
print( 'However, the average strength of modulation was lower during sleep ')
print( '('+M[2]+', '+SEM[2]+') than during the periods on the maze ') 
print( '('+M[0]+', '+SEM[0]+') and rest periods in between trials ')
print( '('+M[1]+', '+SEM[1]+') '+tteststr+'; Fig. 2d). ')   
print(' ')

# firing rates
# get the firing rates of SWR-modulated and non-modulated neurons in awake, ITIs and sleep per subregion
print('---average firing rates---')
for indextype in indextypes:
    print(indextype)
    for sub in subregions:
        M,SEM,tteststr = utilities.getstats(df,indextype+'_firingrate',index=[vars()[sub+'_excited'],vars()[sub+'_inhibited'],vars()[sub+'_unmodulated']],usetest='parametric')
        print( sub+' SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr)
    print(' ')

# firing rated not differentiated by sub region
# get the firing rates of SWR-modulated and non-modulated neurons in awake, ITIs and sleep per subregion
print('---average firing rates not differentiated by sub region---')
for indextype in indextypes:
    M,SEM,tteststr = utilities.getstats(df,indextype+'_firingrate',index=[vars()['PFC_excited'],vars()['PFC_inhibited'],vars()['PFC_unmodulated']],usetest='parametric')
    print( indextype+' firing rates, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr)
    print(' ')

#%% Theta phase locking and running speed correlations

print('*********theta phase locking ********************************')
#find the percentage of theta phase locked and non-phase locked clusters      
M,SEM,tteststr=utilities.getstats(df,'thetaphase_pval_rayleigh',[PFCindex,HCindex],statstype='perc',threshold=['<',0.05])           
print(M[0]+'% of mPFC neurons ('+SEM[0]+') showed a significant phase locking to hippocampal theta oscillations, compared to ')
print(M[1] +'% of hippocampal neurons ('+SEM[1]+', '+tteststr+'; see Fig. 3a-b).')
print(' ')
   
#difference between PFC subregions        
M,SEM,tteststr = utilities.getstats(df,'thetaphase_pval_rayleigh',[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05]) 
print("difference between subregions: ")
print('dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+'; '+tteststr)
print(' ')

#get the rayleighs Z for modulated and non-modulated mPFC clusters
M,SEM,tteststr = utilities.getstats(df,'thetaphase_pval_rayleigh',[vars()['PFC_modulated'],vars()['PFC_unmodulated']],statstype='perc',threshold=['<',0.05]) 
print( '(SWR-modulated, percent of clusters: '+M[0]+', '+SEM[0])
print( '(SWR-unmodulated, percent of clusters: '+M[1]+', '+SEM[1]+'; '+tteststr+'; Fig. 3b)')
print(' ')

#dorsal vs ventral pvalues
print('This effect is was seen across subregions (')
for sub in subregions:
    M,SEM,tteststr = utilities.getstats(df,'thetaphase_pval_rayleigh',[vars()[sub+'_modulated'],vars()[sub+'_unmodulated']],statstype='perc',threshold=['<',0.05]) 
    
    print( 'percentage of clusters, '+sub+', SWR-modulated: '+M[0]+', '+SEM[0]+', ')
    print( 'SWR-unmodulated: '+M[1]+', '+SEM[1]+'; '+tteststr+'.')
print('See Fig. 3b)')
print(' ')

#%%
print('*********running speed correlations ********************************')

#HC vs PFC
M,SEM,tteststr=utilities.getstats(df,'runimmo_pval',[HCindex,PFCindex],statstype='perc',threshold=['<',0.05]) 
                    
print('Spike rates of '+M[0]+'% of hippocampal clusters ('+SEM[0]+') and ')
print(M[1]+'% of mPFC clusters ('+SEM[1]+'; '+tteststr+') were significantly biased towards run or immobility periods (see Fig. 3c-d).')
print(' ')

#difference between PFC subregions        
M,SEM,tteststr = utilities.getstats(df,'runimmo_pval',[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05]) 
print("difference between subregions: ")
print('dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+'; '+tteststr)
print(' ')
    
for SUB in range(len(subregions)):
    
    print('-- '+subregions[SUB]+' --')
    #absolute values (for the figure)
    M,SEM,tteststr=utilities.getstats(df,'runimmo_index',index=[vars()[subregions[SUB]+'_excited'] ,
                                                                vars()[subregions[SUB]+'_inhibited'] ,
                                                                vars()[subregions[SUB]+'_unmodulated'] ],statstype='mean',absvalues=True,usetest='nonparametric')   
    print( 'all cells, absolute average index, '+subregions[SUB]+' SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+'.')
    print(' ')

#look at the speed preferring cells
runcells =  np.flatnonzero(df['runimmo_index']>0)

temp_e = np.intersect1d( runcells ,vars()['PFC_excited'] )
temp_i = np.intersect1d( runcells ,vars()['PFC_inhibited'] )
temp_u = np.intersect1d( runcells ,vars()['PFC_unmodulated'] )

M,SEM,tteststr=utilities.getstats(df,'runimmo_index',index=[temp_e,temp_i,temp_u],statstype='mean',usetest='nonparametric') 
print( 'run cells, average index, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+'.')
print(' ')

#also look at the immobility preferring cells
immocells =  np.flatnonzero(df['runimmo_index']<0)

temp_e = np.intersect1d( immocells,vars()['PFC_excited'] )
temp_i = np.intersect1d( immocells,vars()['PFC_inhibited'] )
temp_u = np.intersect1d( immocells,vars()['PFC_unmodulated'] )

M,SEM,tteststr=utilities.getstats(df,'runimmo_index',index=[temp_e,temp_i,temp_u],statstype='mean',usetest='nonparametric')  
print( 'immobility cells, average index, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+'.')
print(' ')

print('-- supplemental --')

M,SEM,tteststr = utilities.getstats(df,'run_rate',index=[vars()['PFC_modulated'],vars()['PFC_unmodulated']],statstype='mean',returnstring=True) #,usetest='parametric')  
print('run, firing rates SWR-modulated clusters: '+M[0]+', '+SEM[0]+', SWR-unmodulated clusters: '+M[1]+', '+SEM[1]+'; '+tteststr)
M,SEM,tteststr = utilities.getstats(df,'immo_rate',index=[vars()['PFC_modulated'],vars()['PFC_unmodulated']],statstype='mean',returnstring=True) #,usetest='parametric')  
print('immobility, firing rates SWR-modulated clusters: '+M[0]+', '+SEM[0]+', SWR-unmodulated clusters: '+M[1]+', '+SEM[1]+'; '+tteststr)
print(' ')

#%% stats theta phase preference

print('********* theta phase preference ********************************')

ripplemod = ['modulated','unmodulated']

for swr in ripplemod:
    
    for SUB in range(len(subregions)):

        #index = vars()[subregions[SUB]+'_'+swr]
        thetacells =  np.flatnonzero(df['thetaphase_pval_rayleigh']<0.05)
        
        index = np.intersect1d(thetacells, vars()[subregions[SUB]+'_'+swr])
        means = df['thetaphase_mean'][index].values
        
        hist,bins = np.histogram(means,bins=20,range=[-np.pi,np.pi])
        centerbins = bins[0:-1] + np.diff(bins)[0]/2
        #hist = hist / np.sum(hist) * 100 #normalize the histogram so that the total number is the same
        vars()['hist_'+swr+'_'+subregions[SUB]] = hist

    K,pval = scistats.kstest(vars()['hist_'+swr+'_dorsal'],vars()['hist_'+swr+'_ventral'])
    pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
    print('SWR-'+swr+' clusters, theta phase locking dorsal vs ventral')
    print('Kolmogorov-Smirnov difference in distributions: K='+str(round(K,2))+', '+pstring)
    print(' ')

#%% Get stats spatial tuning and head direction tuning

print('*********spatial tuning ********************************')
#find the average spatial tuning score for the hippocampus and mPFC        
M,SEM,tteststr = utilities.getstats(df,'spatialtuning',[HCindex,PFCindex])
print(" a higher spatial tuning score in the hippocampus ")
print('('+M[0]+', '+SEM[0]+') compared to the mPFC clusters ')
print( '('+M[1]+', '+SEM[1]+', '+tteststr+')')
print(' ')

#difference between PFC subregions        
M,SEM,tteststr = utilities.getstats(df,'spatialtuning',[dorsalindex,ventralindex])
print("difference between subregions: ")
print('dorsal: '+M[0]+', '+SEM[0]+', ventral: '+M[1]+', '+SEM[1]+'; '+tteststr)
print(' ')

#get the spatial tuning score for modulated and non-modulated mPFC clusters
M,SEM,tteststr = utilities.getstats(df,'spatialtuning',[vars()['PFC_excited'],vars()['PFC_inhibited'],vars()['PFC_unmodulated']])
print('SWR-unmodulated mPFC clusters showed a higher spatial tuning score ')
print( '('+M[2]+', '+SEM[2]+') compared to SWR-excited ('+M[0]+', '+SEM[0]+') and SWR-inhibited clusters ('+M[1]+', '+SEM[1]+'; '+tteststr+'; Fig. 4b)')
print(' ')

print('This effect is was seen across subregions (')
for sub in subregions:
    M,SEM,tteststr = utilities.getstats(df,'spatialtuning',[vars()[sub+'_excited'],vars()[sub+'_inhibited'],vars()[sub+'_unmodulated']])
    
    print( sub+' SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+'.')
print('See Fig. 4b)')
print(' ')

#%%
print('*********head direction tuning ********************************')

#we want to look at the p-values of less than 0.05, but only for r-values that are positive
#therefore, change the df so that the negative r-values all have p-values of 1
dfpos = df.copy()
dfpos['headdir_pval'][np.flatnonzero(df['headdirindex'].values<0 )]=1
dfpos['headdir_pval'][np.flatnonzero(df['headdir_pval_allo'].values<0.05 )]=1

dfneg = df.copy()
dfneg['headdir_pval'][np.flatnonzero(df['headdirindex'].values>0 )]=1
dfneg['headdir_pval'][np.flatnonzero(df['headdir_pval_allo'].values<0.05 )]=1

print('--- predictive clusters ---')
M,SEM,tteststr = utilities.getstats(dfpos,'headdir_pval',[HCindex,PFCindex],statstype='perc',threshold=['<',0.05]) 
print('(hippocampus: '+M[0]+'% of clusters, '+SEM[0]+', mPFC: '+M[1]+'% of clusters, '+SEM[1]+', '+tteststr+')')
print(' ')
#difference between PFC subregions        
M,SEM,tteststr = utilities.getstats(dfpos,'headdir_pval',[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05]) 
print("difference between subregions: ")
print('dorsal: '+M[0]+'% of clusters, '+SEM[0]+', ventral: '+M[1]+'% of clusters, '+SEM[1]+'; '+tteststr)
print(' ')

print('--- anti-predictive clusters ---')
M,SEM,tteststr = utilities.getstats(dfneg,'headdir_pval',[HCindex,PFCindex],statstype='perc',threshold=['<',0.05]) 
print('(hippocampus: '+M[0]+'% of clusters, '+SEM[0]+', mPFC: '+M[1]+'% of clusters, '+SEM[1]+', '+tteststr+')')
print(' ')

#difference between PFC subregions        
M,SEM,tteststr = utilities.getstats(dfneg,'headdir_pval',[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05]) 
print("difference between subregions: ")
print('dorsal: '+M[0]+'% of clusters, '+SEM[0]+', ventral: '+M[1]+'% of clusters, '+SEM[1]+'; '+tteststr)
print(' ')

# only look at the positive/negative predictive indexes that were not significantly biased toward North or South
predictioncells = np.intersect1d(np.flatnonzero(df['headdir_pval_allo']>0.05),
                                np.flatnonzero(df['headdirindex']>0))
antipredictioncells = np.intersect1d(np.flatnonzero(df['headdir_pval_allo']>0.05),
                                np.flatnonzero(df['headdirindex']<0))
predictiontypes = ['prediction','antiprediction']
tempregions = ['PFC','dorsal','ventral']

for p in predictiontypes:
    print(p+' clusters:')
    for r in tempregions:

        temp_e = np.intersect1d( vars()[p+'cells'],vars()[r+'_excited'] )
        temp_i = np.intersect1d( vars()[p+'cells'],vars()[r+'_inhibited'] )
        temp_u = np.intersect1d( vars()[p+'cells'],vars()[r+'_unmodulated'] )
        
        M,SEM,tteststr=utilities.getstats(df,'headdirindex',index=[temp_e,temp_i,temp_u],statstype='mean',returnstring=True)   
        print('('+r+', head direction spiking index, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+')')
    print(' ')
    
    
#%% directional selectivity - max of three categories

allpl = ['pred','allo','ego']

#create a new variable of the max directional selectivity between the three categories
dftemp=df.copy()
plotvar = np.nanmin( np.vstack(( abs(df['headdir_sh_pval_'+allpl[0]].values),abs(df['headdir_sh_pval_'+allpl[1]].values),abs(df['headdir_sh_pval_'+allpl[2]].values) )),axis=0)
dftemp['headdir_sh_pval_all'] = plotvar 

print('--- directional selectivity ---')
M,SEM,tteststr = utilities.getstats(dftemp,'headdir_sh_pval_all',[HCindex,PFCindex],statstype='perc',threshold=['<',0.05]) 
print('(hippocampus: '+M[0]+'% of clusters, '+SEM[0]+', mPFC: '+M[1]+'% of clusters, '+SEM[1]+', '+tteststr+')')
print(' ')
#difference between PFC subregions        
M,SEM,tteststr = utilities.getstats(dftemp,'headdir_sh_pval_all',[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05]) 
print("difference between subregions: ")
print('dorsal: '+M[0]+'% of clusters, '+SEM[0]+', ventral: '+M[1]+'% of clusters, '+SEM[1]+'; '+tteststr)
print(' ')

#create a new variable of the max directional selectivity between the three categories
dftemp=df.copy()
plotvar = np.nanmax( np.vstack(( abs(df['headdir_index_'+allpl[0]].values),abs(df['headdir_index_'+allpl[1]].values),abs(df['headdir_index_'+allpl[2]].values) )),axis=0)
dftemp['headdir_index_all'] = plotvar 

M,SEM,tteststr=utilities.getstats(dftemp,'headdir_index_all',index=[vars()['PFC_excited'],vars()['PFC_inhibited'],vars()['PFC_unmodulated']],statstype='mean',returnstring=True)   

print('directional selectivity index, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr)
print(' ')

print('--for figure--')
for SUB in range(len(subregions)):

    M,SEM,tteststr=utilities.getstats(dftemp,'headdir_index_all',index=[vars()[subregions[SUB]+'_excited'],
                                                vars()[subregions[SUB]+'_inhibited'],
                                                vars()[subregions[SUB]+'_unmodulated']],statstype='mean',returnstring=True)   
    
    print(subregions[SUB]+', directional selectivity index, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr)

print(' ')

print('--supplementary--')  
for pl in allpl:
    print(pl+', directional selectivity index')
    
    for SUB in range(len(subregions)):
        M,SEM,tteststr=utilities.getstats(df,'headdir_index_'+pl,index=[vars()[subregions[SUB]+'_excited'],
                                                    vars()[subregions[SUB]+'_inhibited'],
                                                    vars()[subregions[SUB]+'_unmodulated']],statstype='mean',returnstring=True,absvalues=True)   
        
        print(subregions[SUB]+', SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr)
    print(' ')

#%% absolute values
print('--- absolute values ---')
predictioncells = np.flatnonzero(df['headdir_pval_allo']>0.05)

for sub in subregions:

    temp_e = np.intersect1d( predictioncells,vars()[sub+'_excited'] )
    temp_i = np.intersect1d( predictioncells,vars()[sub+'_inhibited'] )
    temp_u = np.intersect1d( predictioncells,vars()[sub+'_unmodulated'] )
    
    M,SEM,tteststr=utilities.getstats(df,'headdirindex',index=[temp_e,temp_i,temp_u],statstype='mean',returnstring=True,absvalues=True)   
    print('('+sub+', absolute head direction spiking index, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+')')
print(' ')
        

#%% theta cycle skipping
print('********* theta cycle skipping ********************************')



M,SEM,_=utilities.getstats(df,'cspval_trajec',[vars()[allregions[SUB]+'index']],statstype='perc',threshold=['<',0.05],returnstring=False)                   


M,SEM,_=utilities.getstats(df,'cspval_trajec',[vars()[subregions[SUB]+'_excited'],
                                       vars()[subregions[SUB]+'_inhibited'],
                                       vars()[subregions[SUB]+'_unmodulated'] ],statstype='perc',threshold=['<',0.05],returnstring=False)                   


M,SEM,tteststr = utilities.getstats(df,'cspval_trajec',index=[HCindex,PFCindex],statstype='perc',threshold=['<',0.05])

print('hippocampus, percent of clusters: '+M[0]+'%, '+SEM[0]+')')
print('mPFC, percent of clusters: '+M[1]+'%, '+SEM[1]+'; '+tteststr+')')
print(' ')

#difference between PFC subregions
M,SEM,tteststr = utilities.getstats(df,'cspval_trajec',index=[dorsalindex,ventralindex],statstype='perc',threshold=['<',0.05])
print('(percent of clusters, ventral: '+M[1]+'%, '+SEM[1]+'; dorsal: '+M[0]+'%, '+SEM[0]+'; '+tteststr+', see Fig. 4f).')
print(' ')

# skippingcells = np.flatnonzero(df['cycle_skipping_pval']<0.05)

# temp_e = np.intersect1d(skippingcells,vars()['PFC_excited'] )
# temp_i = np.intersect1d(skippingcells,vars()['PFC_inhibited'] )
# temp_u = np.intersect1d(skippingcells,vars()['PFC_unmodulated'] )

#M,SEM,tteststr = utilities.getstats(df,'cycle_skipping_index',index=[temp_e,temp_i,temp_u],statstype='mean')
M,SEM,tteststr=utilities.getstats(df,'cspval_trajec',[ vars()['PFC_excited'],
                                                       vars()['PFC_inhibited'],
                                                       vars()['PFC_unmodulated'] ],statstype='perc',threshold=['<',0.05])                   

print( '(percent of neurons, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+'; ')
print('See Fig. 4f)')
print(' ')

# temp_d = np.intersect1d(skippingcells,vars()['dorsal_excited'] )
# temp_v = np.intersect1d(skippingcells,vars()['ventral_excited'] )
# M,SEM,tteststr = utilities.getstats(df,'cycle_skipping_index',index=[temp_d,temp_v],statstype='mean')
# print( '(cycle skipping index, dorsal SWR-excited: '+M[0]+', '+SEM[0]+', ventral SWR-excited: '+M[1]+', '+SEM[1]+'; '+tteststr+')')
# print(' ')

print('--for figure--')

for sub in subregions:
    # temp_e = np.intersect1d(skippingcells,vars()[sub+'_excited'] )
    # temp_i = np.intersect1d(skippingcells,vars()[sub+'_inhibited'] )
    # temp_u = np.intersect1d(skippingcells,vars()[sub+'_unmodulated'] )
        
    #M,SEM,tteststr = utilities.getstats(df,'cycle_skipping_index',[temp_e,temp_i,temp_u],statstype='mean')
    
    M,SEM,tteststr=utilities.getstats(df,'cspval_trajec',[ vars()[sub+'_excited'],
                                                           vars()[sub+'_inhibited'],
                                                           vars()[sub+'_unmodulated'] ],statstype='perc',threshold=['<',0.05])                   

    print( sub+' percent of neurons, SWR-excited: '+M[0]+', '+SEM[0]+', SWR-inhibited: '+M[1]+', '+SEM[1]+', SWR-unmodulated: '+M[2]+', '+SEM[2]+'; '+tteststr+')')
