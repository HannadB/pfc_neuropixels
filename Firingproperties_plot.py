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
import matplotlib.pyplot as plt
#from matplotlib_venn import venn2
#import h5py 
import functions.utilities as utilities
import pickle


from matplotlib.ticker import PercentFormatter

#%% Parameters
animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]

filename = 'preprocessed/AllFiringProperties.csv'      
df = pd.read_csv(filename)
Dropbadclusters = True #whether to drop the clusters that didn't pass the quality metrics cutoff
Dropinterneurons = True

figurefolder = 'figures/'
savefigs = True

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

plotmixed=False

# Drop bad clusters
if Dropbadclusters:
    df = df.dropna(subset=['quality_label'])
    df = df.reset_index(drop=True)

if Dropinterneurons:
    interneuronindex = np.flatnonzero(df['fast_interneurons']==1)
    df['fast_interneurons'][interneuronindex]=np.nan
    df = df.dropna(subset=['fast_interneurons'])
    df = df.reset_index(drop=True)

# subregions = ['ACC','PLC','ILC']
# allregions = ['HC','ACC','PLC','ILC']

subregions = ['dorsal','ventral']
allregions = ['HC','dorsal','ventral']

ripplemod=['excited','inhibited','unmodulated']

colorssub=['olive','steelblue'] #['pink','blue','green']
colorsall=['k','olive','steelblue'] #,'green']
markers = ["^","o",">","d","*","1"] #markers per animal
plotmarkers = False
dpi=600 #the dpi for the figures

indextypes = ['awake','ITI','sleep']

HCindex = np.flatnonzero(df['region']=='HC')
# ACCindex = np.flatnonzero(df['region']=='ACC')
# PLCindex = np.flatnonzero(df['region']=='PLC')
# ILCindex = np.flatnonzero(df['region']=='ILC')

dorsalindex = np.flatnonzero(df['region_dv']=='dorsal')
ventralindex = np.flatnonzero(df['region_dv']=='ventral')


def regionstats(data, var, **kwargs):
    """Mean and SEM per region for the bar plots, using the same sessions as the statistical tests:
    hippocampus from all its sessions; dorsal and ventral mPFC from the sessions with recordings
    in both subregions (as in the paired dorsal-ventral comparison)."""
    Mhc, SEMhc, _ = utilities.getstats(data, var, [HCindex], returnstring=False, **kwargs)
    Mdv, SEMdv, _ = utilities.getstats(data, var, [dorsalindex, ventralindex], returnstring=False, **kwargs)
    return {'HC': ([Mhc[0]], [SEMhc[0]]), 'dorsal': ([Mdv[0]], [SEMdv[0]]), 'ventral': ([Mdv[1]], [SEMdv[1]])}

if plotmixed==True:
    modulationtypes = ['excited','inhibited','unmodulated','modulated','mixed']
elif plotmixed==False:
    modulationtypes = ['excited','inhibited','unmodulated','modulated']
    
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
    
    mixedpvalname = indextype+'_mixed_ripplemodulation_pval'
    if plotmixed==True: #for now the mixed pvalue is only for awake
        vars()['mixedindex_'+indextype]  = np.intersect1d( np.flatnonzero( df[pvalname].values >=0.05 ), 
                                                          np.flatnonzero( df[mixedpvalname].values < 0.05 ) ) 
        vars()['unmodulatedindex_'+indextype]  = np.intersect1d( np.flatnonzero( df[pvalname].values >=0.05 ), 
                                                          np.flatnonzero( df[mixedpvalname].values >= 0.05 ) ) 
        
#combinations of indices I need
for mod in modulationtypes:
    for sub in subregions:
        vars()[sub+'_'+mod] = np.intersect1d( vars()[sub+'index'], vars()[mod+'index_awake'] )

#also add  these for the other indextypes
for indextype in indextypes:
    for mod in modulationtypes:
        for sub in subregions:
            vars()[sub+'_'+mod+'_'+indextype] = np.intersect1d( vars()[sub+'index'], vars()[mod+'index_'+indextype] )

#%% number of clusters for each region per session
    
clusterspersession=[]

for animal in animals:
    
    animalindex =  np.flatnonzero( df['animal']==animal )
    Nsessions = np.unique( df['session'][animalindex] )
    animalclusters=[]
    
    for SESSION in Nsessions: #loop through all sessions
        counts=[]
        sessionindex = np.intersect1d( animalindex, np.flatnonzero(df['session']==SESSION) )
        
        for region in allregions:
            
            tempindex = np.intersect1d( vars()[region+'index'], sessionindex ) 
            if animal=="Andy" and region=="HC":
                counts.append( np.nan ) #don'te count the absence of clusters in the HC for Andy, because there was no probe there
            else:
                counts.append( len(tempindex) )
                                
        animalclusters.append( np.hstack(counts) )
        
    clusterspersession.append( np.vstack(animalclusters) )
    
# plot the clustercounts as one dot per session 
plt.figure(dpi=dpi,figsize=(5,5))
for A in range(len(animals)):
    animalclusters = clusterspersession[A]
    scatter = np.linspace(-0.2,0.2,num=len(animalclusters))
    for SESSION in range(len(animalclusters)): #for each session
        for R in range(len(allregions)): #for each subregion
            plt.plot( R+scatter[SESSION],animalclusters[SESSION,R],color=colorsall[R],marker=markers[A],markersize=3 )
#also plot the means in bars 
for R in range(len(allregions)):
    tempvars = np.vstack(clusterspersession)[:,R]
    tempvars = tempvars[np.flatnonzero(~np.isnan(tempvars))] #remove nans
    tempmean = np.mean(tempvars)
    tempsem = np.std(tempvars) / np.sqrt(len(tempvars))
    plt.bar(R,tempmean,yerr=tempsem,width=0.8,fill=False, edgecolor=colorsall[R] )         
plt.xlabel("Regions")
plt.xticks(np.arange(len(allregions)),allregions)
plt.ylabel("Number of good clusters")

print('Up to '+str(int(np.nanmax(np.vstack(clusterspersession))))+' clusters were differentiated from a single subregion per session')

if savefigs:
    plt.savefig(figurefolder+'Fig_1d.svg')
    
plt.show()

#for the table:
# for R in range(len(allregions)):
#     print(allregions[R]+':')
#     for A in range(len(animals)):
#         clusterregion = clusterspersession[A][:,R]
#         if allregions[R]=='HC' and animals[A]=="Andy":
#             print("no HPC probe")
#         else:
#             print(animals[A]+": ["+str(int(np.min(clusterregion)))+','+str(int(np.max(clusterregion)))+']')

#%% Ripple modulation - average modulation

width=0.4

for indextype in indextypes:
    plt.figure(dpi=dpi,figsize=(3,5))
    plt.title('Ripple modulation '+indextype)
    for SUB in range(len(subregions)):

        tempindex_exc = np.intersect1d( vars()[subregions[SUB]+'index'], vars()['excitedindex_'+indextype] ) #get the right subregion and indextype
        tempindex_inh = np.intersect1d( vars()[subregions[SUB]+'index'], vars()['inhibitedindex_'+indextype] )
        mean,SEM,_=utilities.getstats(df,indextype+'_ripplemodulation_mean_zscore',index=[tempindex_exc,tempindex_inh],statstype='mean',returnstring=False)                 

        plt.bar(SUB-0.2,mean[0]['mean'],yerr=SEM[0],fill=True,color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
        plt.bar(SUB+0.2,mean[1]['mean'],yerr=SEM[1],fill=False,hatch='//',width=width,edgecolor=colorssub[SUB])   
        
        #plot the markers per animal
        if plotmarkers:
            for A in range(len(animals)):
                if animals[A] in np.hstack(list(mean[0].keys())):
                    plt.scatter(SUB-0.2+np.linspace(-0.05,0.05,num=len(mean[0][animals[A]])),
                              mean[0][animals[A]],edgecolor='white', linewidth=1, facecolor=colorssub[SUB],marker=markers[A]) #,markersize=5)
                if animals[A] in np.hstack(list(mean[1].keys())):
                    plt.scatter(SUB+0.2+np.linspace(-0.05,0.05,num=len(mean[1][animals[A]])),
                              mean[1][animals[A]],edgecolor='white', linewidth=1, facecolor=colorssub[SUB],marker=markers[A])
                
    plt.xticks(np.arange(len(subregions)),subregions)
    plt.ylabel('Average ripple modulation')  
    plt.ylim(-0.15,0.2)
    if indextype=='awake' and savefigs==True:
        plt.savefig(figurefolder+'Fig_2c.svg')
    plt.show()
    
#%% Ripple modulation - percent of clusters

offsets = [-0.2,0.2] if plotmixed==False else  [-0.2,0,0.2]
width=0.4 if plotmixed == False else 0.2

# also plot the percentage of clusters that is modulated
for indextype in indextypes:
    plt.figure(dpi=dpi,figsize=(3,5))
    plt.title('Ripple modulation '+indextype+', percentage of clusters')
    for SUB in range(len(subregions)):

        negmod = np.flatnonzero(df[indextype+'_ripplemodulation_zscore'].values<0 )
        dftemp = df.copy()
        dftemp[indextype+'_ripplemodulation_pval'][negmod]=1 #temporarily change all negatively modulated significant clusters to 1
        Mexcited,CIexcited,_=utilities.getstats(dftemp,indextype+'_ripplemodulation_pval',index=[vars()[subregions[SUB]+'index']],
                                                    statstype='perc',threshold=['<',0.05],returnstring=False)         
        
        posmod = np.flatnonzero(df[indextype+'_ripplemodulation_zscore'].values>0 )
        dftemp = df.copy()
        dftemp[indextype+'_ripplemodulation_pval'][posmod]=1 #temporarily change all positively modulated significant clusters to 1
        Minhibited,CIinhibited,_=utilities.getstats(dftemp,indextype+'_ripplemodulation_pval',index=[vars()[subregions[SUB]+'index']],
                                                    statstype='perc',threshold=['<',0.05],returnstring=False)         
        
        plt.bar(SUB+offsets[0],Mexcited[0]['mean'],yerr=CIexcited[0],fill=True,color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
        plt.bar(SUB+offsets[1],Minhibited[0]['mean'],yerr=CIinhibited[0],fill=False,hatch='//',width=width,edgecolor=colorssub[SUB])   
        
        #plot mixed
        if plotmixed:
            posmod = np.flatnonzero(df[indextype+'_ripplemodulation_pval'].values<0.05 )
            dftemp = df.copy()
            dftemp[indextype+'_mixed_ripplemodulation_pval'][posmod]=1 #temporarily change all positively modulated significant clusters to 1
            Mmixed,CImixed,_=utilities.getstats(dftemp,indextype+'_mixed_ripplemodulation_pval',index=[vars()[subregions[SUB]+'index']],
                                                        statstype='perc',threshold=['<',0.05],returnstring=False)         
            
            plt.bar(SUB+offsets[2],Mmixed[0]['mean'],yerr=CImixed[0],fill=False,hatch='xx',width=width,edgecolor=colorssub[SUB])   

    plt.xticks(np.arange(len(subregions)),subregions)
    plt.ylabel('Percentage of clusters that is modulated')  
    plt.ylim(0,20)
    if indextype=='awake' and savefigs==True:
        plt.savefig(figurefolder+'Fig_2d.svg')
    plt.show()
    
#%% also plot auto correlation, awake, ITI and sleep ripple mod
indextype_combos = [['awake','ITI'],
                  ['awake','sleep'],
                  ['ITI','sleep']]

# fig,ax=plt.subplots(len(subregions),len(indextypes),figsize=(5,3),dpi=dpi)
# plt.tight_layout()

for I in range(len(indextypes)):
    
    for SUB in range(len(subregions)):
        
        plt.figure(figsize=(5,5),dpi=dpi)

        plt.xlabel( indextype_combos[I][0] )
        plt.ylabel( indextype_combos[I][1] )
        plt.xlim(-1,2)
        plt.ylim(-1,2)
        
        # ax[SUB,I].set(aspect='equal')
        # ax[SUB,I].set_xlabel( indextype_combos[I][0] )
        # ax[SUB,I].set_ylabel( indextype_combos[I][1] )
        # ax[SUB,I].set_ylim(-1,2)
        # ax[SUB,I].set_xlim(-1,2)
        
        findsub = np.flatnonzero(df['region_dv']==subregions[SUB])
        
        xvalues = df[indextype_combos[I][0]+'_ripplemodulation_mean_zscore'].values[findsub]
        yvalues = df[indextype_combos[I][1]+'_ripplemodulation_mean_zscore'].values[findsub]
        keepvalues = np.intersect1d( np.flatnonzero(~np.isnan(xvalues)),np.flatnonzero(~np.isnan(yvalues)) )
        
        plt.plot(xvalues[keepvalues],yvalues[keepvalues],color=colorssub[SUB],marker='o',markersize=5,linestyle='None')
        
        plt.axvline(0,color='grey',linestyle='--',lw=0.5)
        plt.axhline(0,color='grey',linestyle='--',lw=0.5)
        slope, intercept, r, pval, std_err = scistats.linregress(xvalues[keepvalues],yvalues[keepvalues])
        pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
        plt.title(subregions[SUB]+' ripple modulation '+indextype_combos[I][0]+' vs '+indextype_combos[I][1]+' r='+str(round(r,3))+', '+pstring)
        plt.plot(xvalues, intercept + slope*xvalues, 'k',lw=0.5)
        plt.show()

#%% plot the overall firing rate for SWR excited, inhibited and unmodulated clusters

#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1

for indextype in indextypes:
    plotvar = indextype+'_firingrate'
    
    plt.figure(dpi=dpi,figsize=(3,5))
    plt.title(plotvar)
    
    for SUB in range(len(subregions)):
        
        if plotmixed==True:
            index=[ vars()[subregions[SUB]+'_excited_'+indextype],
                    vars()[subregions[SUB]+'_inhibited_'+indextype],
                    vars()[subregions[SUB]+'_unmodulated_'+indextype],
                    vars()[subregions[SUB]+'_mixed_'+indextype]]
        elif plotmixed==False:
            index=[vars()[subregions[SUB]+'_excited_'+indextype],
                    vars()[subregions[SUB]+'_inhibited_'+indextype],
                    vars()[subregions[SUB]+'_unmodulated_'+indextype]]
            
        M,SEM,_=utilities.getstats(df,plotvar,index=index,statstype='mean',returnstring=False)   
        
        for P in range(len(M)):
            plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   

    plt.xticks(np.arange(len(subregions)),subregions) 
    plt.ylabel('Firing rate (Hz)') 
    plt.ylim(0,13)
    if indextype=='awake' and savefigs==True:
        plt.savefig(figurefolder+'Fig_2e.svg')
    plt.show()
    
#%% Plot bargraphs spatial tuning

plotvar = 'spatialtuning'

width=0.8
 
plt.figure(dpi=dpi,figsize=(3,5))
plt.title(plotvar)

for SUB in range(len(allregions)):

    M,SEM = regionstats(df,plotvar,statstype='mean')[allregions[SUB]]           

    plt.bar(SUB,M[0]['mean'],yerr=SEM[0],fill=True,color=colorsall[SUB],width=width,edgecolor=colorsall[SUB])   
    
#plt.ylim(bottom=1) #the minimum score is 1
plt.xticks(np.arange(len(allregions)),allregions)
#plt.ylabel('Average score')  
plt.ylim(0,1)
if savefigs:
    plt.savefig(figurefolder+'Fig_3b_left.svg')
plt.show()

# also differentiate between SWR modulated and non-modulated clusters    
#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1

plt.figure(dpi=dpi,figsize=(4,5))
plt.title(plotvar)

for SUB in range(len(subregions)):

    if plotmixed==True:
        index=[ vars()[subregions[SUB]+'_excited'],
                vars()[subregions[SUB]+'_inhibited'],
                vars()[subregions[SUB]+'_unmodulated'],
                vars()[subregions[SUB]+'_mixed']]
    elif plotmixed==False:
        index=[vars()[subregions[SUB]+'_excited'],
                vars()[subregions[SUB]+'_inhibited'],
                vars()[subregions[SUB]+'_unmodulated']]
            
    M,SEM,_=utilities.getstats(df,plotvar,index=index,statstype='mean',returnstring=False)   

    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   

#plt.ylim(bottom=1)
plt.xticks(np.arange(len(subregions)),subregions)  
plt.ylim(0,0.7)
#plt.yticks(np.arange(0,0.25,0.05))
if savefigs:
    plt.savefig(figurefolder+'Fig_3b_right.svg')
plt.show()

#%% spatial tuning percentages

plotvar = 'spatialtuning_pval'

width=0.8
 
plt.figure(dpi=dpi,figsize=(3,5))
plt.title(plotvar)

for SUB in range(len(allregions)):

    M,SEM = regionstats(df,plotvar,statstype='perc',threshold=['<',0.05])[allregions[SUB]]           

    plt.bar(SUB,M[0]['mean'],yerr=SEM[0],fill=True,color=colorsall[SUB],width=width,edgecolor=colorsall[SUB])   
    
plt.xticks(np.arange(len(allregions)),allregions)
plt.ylabel('Percentage of clusters')  
#plt.ylim(0,0.8)
plt.show()


# also differentiate between SWR modulated and non-modulated clusters    
#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1

plt.figure(dpi=dpi,figsize=(4,5))
plt.title(plotvar)

for SUB in range(len(subregions)):
    
    if plotmixed==True:
        index=[ vars()[subregions[SUB]+'_excited'],
                vars()[subregions[SUB]+'_inhibited'],
                vars()[subregions[SUB]+'_unmodulated'],
                vars()[subregions[SUB]+'_mixed']]
    elif plotmixed==False:
        index=[ vars()[subregions[SUB]+'_excited'],
                vars()[subregions[SUB]+'_inhibited'],
                vars()[subregions[SUB]+'_unmodulated']]
            
    M,SEM,_=utilities.getstats(df,plotvar,index=index,statstype='perc',threshold=['<',0.05],returnstring=False)   

    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   

plt.xticks(np.arange(len(subregions)),subregions)  
plt.ylabel('Percentage of clusters') 
plt.show()

    
#%% Plot bargraphs head direction selectivity

allpl = ['pred','allo','ego']

# percentage of cells - min of the three categories
width=0.8
 
plt.figure(dpi=dpi,figsize=(3,5))
plt.title('directional selectivity, percent of clusters')

#create a new variable of the max directional selectivity between the three categories
dftemp=df.copy()
plotvar = np.nanmin( np.vstack(( abs(df['headdir_sh_pval_'+allpl[0]].values),abs(df['headdir_sh_pval_'+allpl[1]].values),abs(df['headdir_sh_pval_'+allpl[2]].values) )),axis=0)
dftemp['headdir_sh_pval_all'] = plotvar 

for SUB in range(len(allregions)):

    
    M,SEM = regionstats(dftemp,'headdir_sh_pval_all',statstype='perc',threshold=['<',0.05])[allregions[SUB]]           

    plt.bar(SUB,M[0]['mean'],yerr=SEM[0],fill=True,color=colorsall[SUB],width=width,edgecolor=colorsall[SUB])   

plt.ylim(0,50)
plt.axhline(15,color='white',linestyle='--')
plt.xticks(np.arange(len(allregions)),allregions)
plt.ylabel('% of clusters')  

if savefigs:
    plt.savefig(figurefolder+'Fig_3d_left.svg')
plt.show()

# height of the index - max of three categories

# differentiate between SWR modulated and non-modulated clusters    
#[excited,inhibited,unmodulated] if plotmixed=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1

#then look at the height of the prediction index
plt.figure(dpi=dpi,figsize=(4,5))
plt.title('directional selectivity, all')

#create a new variable of the max directional selectivity between the three categories
dftemp=df.copy()
plotvar = np.nanmax( np.vstack(( abs(df['headdir_index_'+allpl[0]].values),abs(df['headdir_index_'+allpl[1]].values),abs(df['headdir_index_'+allpl[2]].values) )),axis=0)
dftemp['headdir_index_all'] = plotvar 

for SUB in range(len(subregions)):

    M,SEM,_=utilities.getstats(dftemp,'headdir_index_all',index=[vars()[subregions[SUB]+'_excited'],
                                                vars()[subregions[SUB]+'_inhibited'],
                                                vars()[subregions[SUB]+'_unmodulated']],statstype='mean',returnstring=False)   
    #plot
    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   

plt.xticks(np.arange(len(subregions)),subregions)  
plt.ylim(0,0.8)
if savefigs:
    plt.savefig(figurefolder+'Fig_3d_right.svg')
plt.show()
    
#%% Head direction selectivity per category

allpl = ['pred','allo','ego']
for pl in allpl:
    
    # also differentiate between SWR modulated and non-modulated clusters    
    #[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
    offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
    fills = [True,False,False] if plotmixed==False else [True,False,False,False]
    hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
    width=0.2 if plotmixed == False else 0.1
    
    #then look at the height of the prediction index
    plt.figure(dpi=dpi,figsize=(4,5))
    plt.title('directional selectivity, '+pl)
    
    for SUB in range(len(subregions)):
        
        predictioncells = np.flatnonzero(df['headdir_index_'+pl]>0)
        
        temp_e = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_excited'] )
        temp_i = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_inhibited'] )
        temp_u = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_unmodulated'] )
        index = [temp_e,temp_i,temp_u]
        if plotmixed:
            temp_m = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_mixed'] )
            index.append( temp_m )
        
        M,SEM,_=utilities.getstats(df,'headdir_index_'+pl,index=index,statstype='mean',returnstring=False)   
        #plot
        for P in range(len(M)):
            plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
        
        #do the same for the anti-predictive cells (predictive of alternative choice)
        predictioncells = np.flatnonzero(df['headdir_index_'+pl]<0)
        temp_e = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_excited'] )
        temp_i = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_inhibited'] )
        temp_u = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_unmodulated'] )
        index = [temp_e,temp_i,temp_u]
        if plotmixed:
            temp_m = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_mixed'] )
            index.append( temp_m )
        
        M,SEM,_=utilities.getstats(df,'headdir_index_'+pl,index=index,statstype='mean',returnstring=False)   
    
        for P in range(len(M)):
            plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
    
    plt.xticks(np.arange(len(subregions)),subregions)  
    plt.ylim(-0.6,0.8)
    if savefigs:
        plt.savefig(figurefolder+'Fig_S3b_'+pl+'.svg')
    plt.show()

#%% Plot Theta cycle skipping

#first plot the percentage of clusters that shows significant cycle skipping properties
plotvar='cspval_trajec' #'cycle_skipping_pval'
width=0.8

plt.figure(dpi=dpi,figsize=(3,5))
plt.title('theta cycle skipping, percentage of clusters')

for SUB in range(len(allregions)):

    M,SEM = regionstats(df,plotvar,statstype='perc',threshold=['<',0.05])[allregions[SUB]]                   
    plt.bar(SUB,M[0]['mean'],yerr=SEM[0],fill=True,color=colorsall[SUB],width=width,edgecolor=colorsall[SUB])   

plt.xticks(np.arange(len(allregions)),allregions)
#plt.ylabel('Percentage of clusters that shows cycle skipping')  
plt.ylim(0,70)
if savefigs:
    plt.savefig(figurefolder+'Fig_3f_left.svg')
plt.show()
    
#  Height of the cycle skipping index (only for cycle skipping clusters)
# also differentiate between SWR modulated and non-modulated clusters    
#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1

plt.figure(dpi=dpi,figsize=(4,5))
plt.title('Theta cycle skipping, percentage of neurons')
plt.xticks(np.arange(len(subregions)),subregions)
plotvar='cycle_skipping_index'#'csi_trajec' #'cycle_skipping_index'

for SUB in range(len(subregions)):
    
    # skippingcells = np.flatnonzero(df['cspval_trajec']<0.05) #'cycle_skipping_pval'
    
    # temp_e = np.intersect1d( skippingcells,vars()[subregions[SUB]+'_excited'] )
    # temp_i = np.intersect1d( skippingcells,vars()[subregions[SUB]+'_inhibited'] )
    # temp_u = np.intersect1d( skippingcells,vars()[subregions[SUB]+'_unmodulated'] )
    # index = [temp_e,temp_i,temp_u]
    # if plotmixed:
    #     temp_m = np.intersect1d( predictioncells,vars()[subregions[SUB]+'_mixed'] )
    #     index.append( temp_m )
        
    #M,SEM,_=utilities.getstats(df,plotvar,index=index,statstype='mean',returnstring=False) 
    
    M,SEM,_=utilities.getstats(df,'cspval_trajec',[vars()[subregions[SUB]+'_excited'],
                                            vars()[subregions[SUB]+'_inhibited'],
                                            vars()[subregions[SUB]+'_unmodulated'] ],statstype='perc',threshold=['<',0.05],returnstring=False)                   
    
    #plot
    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
    
plt.ylim(0,40)
if savefigs:
    plt.savefig(figurefolder+'Fig_3f_right.svg')
plt.show()

#%% Plot Theta phase locking

#first plot the percentage of clusters that is significantly phase-locked to theta
plotvar='thetaphase_pval_rayleigh'
width=0.8

plt.figure(dpi=dpi,figsize=(3,5))
plt.title(plotvar+', percentage of clusters')

for SUB in range(len(allregions)):

    M,SEM = regionstats(df,plotvar,statstype='perc',threshold=['<',0.05])[allregions[SUB]]                   
    plt.bar(SUB,M[0]['mean'],yerr=SEM[0],fill=True,color=colorsall[SUB],width=width,edgecolor=colorsall[SUB])   

plt.xticks(np.arange(len(allregions)),allregions)
plt.ylabel('Percentage of clusters that is modulated')  
plt.ylim(0,100)
if savefigs:
    plt.savefig(figurefolder+'Fig_2f.svg')
plt.show()

# Then plot the phase locking of SWR modulated and non-modulated clusters
#  Height of the cycle skipping index (only for cycle skipping clusters)
# also differentiate between SWR modulated and non-modulated clusters    
#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1

plt.figure(dpi=dpi,figsize=(3,5))
plt.title('Theta phase locking')
plt.xticks(np.arange(len(subregions)),subregions)
plt.ylabel('Percentage of clusters that is modulated')

for SUB in range(len(subregions)):

    if plotmixed==False:
        index = [   vars()[subregions[SUB]+'_excited'],
                    vars()[subregions[SUB]+'_inhibited'],
                    vars()[subregions[SUB]+'_unmodulated']]
    elif plotmixed==True:
        index = [   vars()[subregions[SUB]+'_excited'],
                    vars()[subregions[SUB]+'_inhibited'],
                    vars()[subregions[SUB]+'_unmodulated'],
                    vars()[subregions[SUB]+'_mixed']]


    M,SEM,_=utilities.getstats(df,'thetaphase_pval_rayleigh',index=index,statstype='perc',threshold=['<',0.05],returnstring=False)   
    
    #plot
    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
    
plt.ylim(0,85)
if savefigs:
    plt.savefig(figurefolder+'Fig_2g.svg')
plt.show()

#%% Plot correlation between spiking rate and running speed

width=0.8
plt.figure(dpi=dpi,figsize=(3,5))
plt.title('Significant difference between run an immobility')

for SUB in range(len(allregions)):

    M,SEM = regionstats(df,'runimmo_pval',statstype='perc',threshold=['<',0.05])[allregions[SUB]]                   
    plt.bar(SUB,M[0]['mean'],yerr=SEM[0],fill=True,color=colorsall[SUB],width=width,edgecolor=colorsall[SUB])  

plt.xticks(np.arange(len(allregions)),allregions)
plt.ylabel('Percent of clusters')  
plt.ylim(0,80)
plt.show()

# Then plot the average speed-spiking correlations of SWR modulated and non-modulated clusters
#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1
    
plt.figure(dpi=dpi,figsize=(4,5))
plt.title('Run/immobility index')
plt.xticks(np.arange(len(subregions)),subregions)
plt.ylabel('absolute run/immo index')

for SUB in range(len(subregions)):
    
    if plotmixed==False:
        index = [   vars()[subregions[SUB]+'_excited'],
                    vars()[subregions[SUB]+'_inhibited'],
                    vars()[subregions[SUB]+'_unmodulated']]
    elif plotmixed==True:
        index = [   vars()[subregions[SUB]+'_excited'],
                    vars()[subregions[SUB]+'_inhibited'],
                    vars()[subregions[SUB]+'_unmodulated'],
                    vars()[subregions[SUB]+'_mixed']]

    M,SEM,_=utilities.getstats(df,'runimmo_index',index=index,statstype='mean',returnstring=False,absvalues=True)   

    #plot
    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
    
plt.ylim(0,0.5)
plt.show()

#%% positive and negative run/immo index separately

# Then plot the average speed-spiking correlations of SWR modulated and non-modulated clusters
#[excited,inhibited,unmodulated] if plotmixes=False else [excited,inhibited,unmodulated,mixed]
offsets = [-0.2,0,0.2] if plotmixed==False else  [-0.15,-0.05,0.05,0.15]
fills = [True,False,False] if plotmixed==False else [True,False,False,False]
hatch = [None,'//',None] if plotmixed==False else [None,'//',None,'xx']
width=0.2 if plotmixed == False else 0.1
    
plt.figure(dpi=dpi,figsize=(4,5))
plt.title('Run/immobility index')
plt.xticks(np.arange(len(subregions)),subregions)
plt.ylabel('run/immo index')
for SUB in range(len(subregions)):
    
    runcells = np.flatnonzero(df['runimmo_index']>0)
    
    temp_e = np.intersect1d( runcells,vars()[subregions[SUB]+'_excited'] )
    temp_i = np.intersect1d( runcells,vars()[subregions[SUB]+'_inhibited'] )
    temp_u = np.intersect1d( runcells,vars()[subregions[SUB]+'_unmodulated'] )
    index = [temp_e,temp_i,temp_u]
    if plotmixed:
        temp_m = np.intersect1d( runcells,vars()[subregions[SUB]+'_mixed'] )
        index.append( temp_m )
        
    M,SEM,_=utilities.getstats(df,'runimmo_index',index=index,statstype='mean',returnstring=False)   

    #plot
    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
    
    # #plot markers
    # for O in range(len(M)):
    #     tempplot = np.vstack([M[O][animal] for animal in animals if animal in M[O].keys()])
    #     scatter = np.linspace(-0.05,0.05,num=len(tempplot))
    #     plt.plot( scatter+SUB+offsets[O], tempplot,'ko',markersize=1)

    immocells = np.flatnonzero(df['runimmo_index']<0)
    
    temp_e = np.intersect1d( immocells,vars()[subregions[SUB]+'_excited'] )
    temp_i = np.intersect1d( immocells,vars()[subregions[SUB]+'_inhibited'] )
    temp_u = np.intersect1d( immocells,vars()[subregions[SUB]+'_unmodulated'] )
    index = [temp_e,temp_i,temp_u]
    if plotmixed:
        temp_m = np.intersect1d( runcells,vars()[subregions[SUB]+'_mixed'] )
        index.append( temp_m )
        
    M,SEM,_=utilities.getstats(df,'runimmo_index',index=index,statstype='mean',returnstring=False)   

    #plot
    for P in range(len(M)):
        plt.bar(SUB+offsets[P],M[P]['mean'],yerr=SEM[P],fill=fills[P],hatch=hatch[P],color=colorssub[SUB],width=width,edgecolor=colorssub[SUB])   
    
    # #plot markers
    # for O in range(len(M)):
    #     tempplot = np.vstack([M[O][animal] for animal in animals if animal in M[O].keys()])
    #     scatter = np.linspace(-0.05,0.05,num=len(tempplot))
    #     plt.plot( scatter+SUB+offsets[O], tempplot,'ko',markersize=1)
        
plt.ylim(-0.5,0.5)
plt.show()

#%% Plot correlation between spatial tuning and run/immobility index

for SUB in range(len(subregions)):
    
    plt.figure(dpi=dpi,figsize=(5,5))
    plt.title(subregions[SUB])

    xvalues = df['spatialtuning'].values[vars()[subregions[SUB]+'index']]
    yvalues = df['runimmo_index'].values[vars()[subregions[SUB]+'index']]
    keepvalues = np.intersect1d( np.flatnonzero(~np.isnan(xvalues)),np.flatnonzero(~np.isnan(yvalues)) )
    
    plt.plot(xvalues[keepvalues],yvalues[keepvalues],color=colorssub[SUB],marker='o',markersize=1,linestyle='None')
    
    slope, intercept, r, pval, std_err = scistats.linregress(xvalues[keepvalues],yvalues[keepvalues])
    pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
    print(subregions[SUB]+' spatial tuning vs run index tuning Pearsons r='+'{0:.3f}'.format(r)+' '+pstring)
    plt.plot(xvalues, intercept + slope*xvalues, colorssub[SUB],lw=2)
    plt.xlim(0,2)
    plt.xlabel('spatial information (bits/spike)')
    plt.ylim(-1,1)
    plt.ylabel('run/immobility index')
    plt.show()
    
#%% Plot correlation between implantation depth and spatial tuning

plt.figure(dpi=dpi,figsize=(5,5))

for SUB in range(len(subregions)):

    xvalues = df['thetaphase_mean'].values[vars()[subregions[SUB]+'index']]
    yvalues = df['true_depth'].values[vars()[subregions[SUB]+'index']]
    keepvalues = np.intersect1d( np.flatnonzero(~np.isnan(xvalues)),np.flatnonzero(~np.isnan(yvalues)) )
    
    plt.plot(xvalues[keepvalues],yvalues[keepvalues],color=colorssub[SUB],marker='o',markersize=1,linestyle='None')
    
    slope, intercept, r, pval, std_err = scistats.linregress(xvalues[keepvalues],yvalues[keepvalues])
    pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
    print(subregions[SUB]+' spatial tuning vs head direction tuning Pearsons r='+'{0:.3f}'.format(r)+' '+pstring)
    #plt.plot(xvalues, intercept + slope*xvalues, colorssub[SUB],lw=2)
    #plt.xlim(0,2.5)
    plt.ylim(6500,500)
    plt.xlabel('mean theta phase')
    plt.ylabel('implantation depth')
    
plt.show()
    
#%% Plot the spatial tuning curves per swr-modulation category

statsfolder = 'preprocessed/'

ripplemod=['excited','inhibited','unmodulated']

with open(statsfolder+"spatial_ratemap.pkl", "rb") as file:
    alldict = pickle.load(file)

for SUB in range(len(subregions)):
    
    for swr in ripplemod:
        
        colorfig = np.vstack( alldict[subregions[SUB]][swr]['ratemap_raw'] )
        peaknormalized = np.vstack( [ colorfig[CLUSTER,:] / np.max(colorfig[CLUSTER,:]) for CLUSTER in range(colorfig.shape[0]) ]) #normalize to peak
        
        colorfig = peaknormalized[ np.flatnonzero(~np.isnan(peaknormalized[:,0])), :] #remove nans
        #colorfig = colorfig[ np.flatnonzero(~np.isnan(colorfig[:,0])), :] #remove nans
        sortingindex = np.argsort( np.argmax(colorfig,axis=1) )
        
        plt.figure(dpi=dpi,figsize=(7.5,5))
        plt.title(subregions[SUB]+', swr-'+swr)
        
        plt.imshow(colorfig[sortingindex,:],cmap='viridis',aspect='auto',origin='lower',
                  interpolation='none',extent=[0,23,0,len(colorfig)]) #,vmax=0,vmin=-10)
        plt.colorbar(label='z-score')   
        #plt.plot(np.arange(24),colorfig[0:10,:].T)
        plt.xticks([0,11.5,23],['start','center','end'])
        
        plt.axvline(11.5,color='white')
        goalarmtuning = np.flatnonzero(np.argmax( colorfig[sortingindex,:], axis=1)>=11.5)[0]
        plt.axhline(goalarmtuning,color='white')
        
        plt.show()
        
        percgoal = (colorfig.shape[0] - goalarmtuning) / colorfig.shape[0] * 100
        percstart = goalarmtuning / colorfig.shape[0] * 100
        print(subregions[SUB]+', SWR-'+swr+', percent in goal arm: '+str(round(percgoal,2))+'%, start arm: '+str(round(percstart,2))+'%')

        
#%% average ratemap per subregion

statsfolder = 'preprocessed/'

ripplemod=['unmodulated'] #['excited','inhibited','unmodulated']

with open(statsfolder+"spatial_ratemap.pkl", "rb") as file:
    alldict = pickle.load(file)

for SUB in range(len(subregions)):
    
    plt.figure(dpi=dpi,figsize=(7.5,5))
    plt.title(subregions[SUB])
        
    subregion_tempvars=[]
    for swr in ripplemod:

        subregion_tempvars.append( np.vstack( alldict[subregions[SUB]][swr]['ratemap_raw'] ) )
    
    tempvars = np.vstack(subregion_tempvars)
    tempmean = np.nanmean(tempvars,axis=0)
    tempsem = np.nanstd(tempvars,axis=0)/np.sqrt(len(tempvars))
    plt.plot(np.arange(24),tempmean,color=colorssub[SUB])
    plt.fill_between(np.arange(24),tempmean-tempsem,tempmean+tempsem,color=colorssub[SUB],alpha=0.5)
    plt.xticks([0,11,23],['start','center','end'])
    #plt.axhline(0,color='grey',linestyle='--')
    
        #plt.ylim(-1,1)
    #plt.ylim(0,11)   
    plt.show()

#%% Plot the spike rates during run, immobility and swrs

for swr in ripplemod:
    
    plt.figure(figsize=(3,5),dpi=dpi)
    plt.title('SWR-'+swr)
    
    for SUB in range(len(subregions)):
        
        color = colorssub[SUB]
        
        M,SEM,tteststr = utilities.getstats_paired(df,['run_rate','immo_rate','swr_rate'],index=vars()[subregions[SUB]+'_'+swr],statstype='mean',returnstring=False)  
        
        plt.errorbar(np.arange(3),[M[0]['mean'],M[1]['mean'],M[2]['mean']],yerr=np.hstack(SEM),color=color,marker='o')
        
        plt.xticks([0,1,2],['run','immobility','SWRs'])
        plt.ylim(0,13)

    plt.show()

#%% plot the distribution of theta phase preferences

""" plot a polar scatter plot of mean vs rbar for every subregion x swrmodulation category (6 plots) """

for SUB in range(len(subregions)):
    
    for swr in ripplemod:

        #index = vars()[subregions[SUB]+'_'+swr]
        thetacells =  np.flatnonzero(df['thetaphase_pval_rayleigh']<0.05)
        
        index = np.intersect1d(thetacells, vars()[subregions[SUB]+'_'+swr])
        means = df['thetaphase_mean'][index].values
        rbars = df['thetaphase_rbar'][index].values

        color = colorssub[SUB]
        
        #polar plot
        plt.figure(dpi=dpi)
        ax = plt.subplot(projection='polar')
        
        ax.scatter(means,rbars,color=color,alpha=0.5,marker='o')
        ax.set_title(subregions[SUB]+', swr-'+swr)
        #ax.set_yticklabels([])
        plt.ylim(0,0.6)
        ax.set_theta_zero_location('S')
        if savefigs:
            plt.savefig(figurefolder+'Fig_2h_left_'+swr+'_'+subregions[SUB]+'.svg')
        plt.show()

#%% plot the distribution of theta phase preferences

""" bar plots of phase """

for swr in ripplemod:
            
    fig,ax=plt.subplots(2,1,dpi=dpi,figsize=(5,5),sharey=True,sharex=True)
    plt.suptitle('SWR-'+swr)
    
    for SUB in range(len(subregions)):

        #index = vars()[subregions[SUB]+'_'+swr]
        thetacells =  np.flatnonzero(df['thetaphase_pval_rayleigh']<0.05)
        
        index = np.intersect1d(thetacells, vars()[subregions[SUB]+'_'+swr])
        means = df['thetaphase_mean'][index].values
        
        vars()['values_'+swr+'_'+subregions[SUB]] = means 
        
        color = colorssub[SUB]
        
        hist,bins = np.histogram(means,bins=20,range=[-np.pi,np.pi])
        centerbins = bins[0:-1] + np.diff(bins)[0]/2
        hist = hist / np.sum(hist) #normalize the histogram to get the fraction instead of counts
        
        
        ax[SUB].bar(centerbins,hist,color=colorssub[SUB],edgecolor='k',width=np.diff(bins)[0])
        ax[SUB].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        
    ax[SUB].set_xticks([-np.pi,-np.pi/2,0,np.pi/2,np.pi])
    ax[SUB].set_xticklabels(['-π','-π/2','0','π/2','π'])
    
    #KS test
    # K,pval = scistats.kstest(vars()['hist_'+swr+'_dorsal'],vars()['hist_'+swr+'_ventral'])
    # pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
    # print('SWR-'+swr+' clusters, theta phase locking dorsal vs ventral')
    # print('Kolmogorov-Smirnov difference in distributions: K='+str(round(K,2))+', '+pstring)
    # print(' ')
    
    #Watson's U test
    U, pval = utilities.watson_u2_test(vars()['values_'+swr+'_dorsal'],vars()['values_'+swr+'_ventral'])
    pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
    print('SWR-'+swr+' clusters, theta phase locking dorsal vs ventral')
    print('Watsons U² two-sample test: U²='+str(round(U,2))+', '+pstring)
    print(' ')
    
    if savefigs:
        plt.savefig(figurefolder+'Fig_2h_right_'+swr+'.svg')
    plt.show()

#Watson's U test for excited and inhibted together:
values_modulated_dorsal = np.hstack(( vars()['values_excited_dorsal'], vars()['values_inhibited_dorsal'] ))
values_modulated_ventral = np.hstack(( vars()['values_excited_ventral'], vars()['values_inhibited_ventral'] ))
U, pval = utilities.watson_u2_test(values_modulated_dorsal,values_modulated_ventral)
pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
print('SWR-modulated clusters, theta phase locking dorsal vs ventral')
print('Watsons U² two-sample test: U²='+str(round(U,2))+', '+pstring)
print(' ')
    
    