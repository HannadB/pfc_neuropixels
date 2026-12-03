#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 30 14:13:19 2021

@author: hanna
"""
from glob import glob
from pathlib import Path

import numpy as np
from fklab.io import spikeGLX
from fklab.io.neuralynx.nlx_sync import nlx_retrieve_event
from fklab.io.neuralynx.nlx_sync import nlx_start_recording_time
from fklab.io.spikeGLX.glx_sync import glx_extra_sync_signal
from fklab.signals.time_alignment import TimeAlignment 

from functions.utilities import get_parameters, concatenate_sessions, get_filenumber

#%% Loop through all animals and save the time alignment results per session and per probe

animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"]
regions = "HC","PFC"
Type = "ap"

for animal in animals:

    print("Starting time alignment " + animal)
    # Get the parameters per animal
    params = get_parameters(animal)

    # loop through all sessions
    for SESSION in range(len(params["Alldates"])):

        #get the right folders
        folders, folder = concatenate_sessions(SESSION, params)
        
        for folder in folders: #for concatenated sessions there are multiple folders, for other sessions there is just one
            # get the neuralynx time
            nlx_file = Path(folder + "neuralynx/Events.nev")
            
            try:
                nlx_data = nlx_retrieve_event(nlx_file)
            except:
                # different configuration (not sure how to know which one to use, so just try them all)
                datalengths=[]
                for port in range(2):
                    for bit in range(9):
                        #print(str(port)+','+str(bit)+': data length '+str( len(nlx_retrieve_event(nlx_file, ttl_event=(port,bit))) ) )
                        datalengths.append( np.hstack(( port,bit,len(nlx_retrieve_event(nlx_file, ttl_event=(port,bit))) )) )
                findsetup = np.argmax(np.vstack(datalengths)[:,2]) #pick the one with the most pulses (most of them will be 0)
                port = int(np.vstack(datalengths)[findsetup,0])
                bit = int(np.vstack(datalengths)[findsetup,1])
                
                nlx_data = nlx_retrieve_event(nlx_file, ttl_event=(port,bit) ) 

            for region in regions:
                # get the spikeglx times for this region
                if "sn_" + region in params:
                    filenr = get_filenumber(params["sn_" + region],folder)
                    glx_file = Path( glob(folder + "neuropixels/*.imec" + str(filenr) + "."+Type+".bin")[0])
                 
                    #time alignment modes: MODE_01 = constant onset, variable width
                                            #MODE_10 = variable onset, constant width

                    glx_data = glx_extra_sync_signal(glx_file)
                    
                    ta = TimeAlignment({"nlx": nlx_data, "npx": glx_data},mode=TimeAlignment.MODE_10)
                    time_offset, offset_std = ta.avg_time_offset('npx')
                    if offset_std > 10: #if it's the wrong time alignment method, the STD is way off (like 200+)
                        ta = TimeAlignment({"nlx": nlx_data, "npx": glx_data},mode=TimeAlignment.MODE_01)
                        time_offset, offset_std = ta.avg_time_offset('npx')

                    print(animal+' '+params['Alldates'][SESSION]+' '+region+': Time offset: M='+str(np.round(time_offset+nlx_start_recording_time(nlx_file),2) )+', SD:'+str(np.round(offset_std,2)) )

                    ta.save(folder + "/processed/time_alignment_"+Type+"_"+region+".h5")
                        
                else:
                    print(region + " probe not found")
        print("Session " + str(SESSION) + " done")
    print(animal + " done")


#%% plot the time alignment results
import matplotlib.pyplot as plt
from fklab.signals.time_alignment import plot_time_alignment_result

animal = "Felix"  # pick an animal
SESSION = 8
region = "PFC"  # region of which to check the ripple modulation
Type = 'ap' #open the lf instead of the ap files

# load the time alignment result(s)
ta = TimeAlignment.load(folders[-1] + "/processed/time_alignment_"+Type+"_"+region+".h5")

(fig,ax)=plt.subplots()
plot_time_alignment_result(ta,from_label='npx',to_label='nlx',ax=ax)
plt.ylim(6000+1.6052e9,12500+1.6052e9)
#plt.xlim(640,650)

#%% plot the glx pulse

import matplotlib.pyplot as plt

plt.figure(dpi=400)
y = np.hstack(( [20]*10,np.linspace(20,10,num=10),[10]*10,np.linspace(10,20,num=10) )) #plot the pulses between 10 and 20 on the y-axis (arbitraty numbers)
    
for PULSE in range(1445,1455):
    pulse = [glx_data[PULSE,0],glx_data[PULSE,1],glx_data[PULSE+1,0]] #pulse 0,1,2 (to plot one pulse: up-up, up-down, down-down, down-up)
    x = np.hstack((np.linspace(pulse[0],pulse[1],num=10),[pulse[1]]*10,np.linspace(pulse[1],pulse[2],num=10),[pulse[2]]*10))
    plt.plot(x,y,'k')

#%%for PULSE in range(3350,3360):
    pulse = [glx_data_HC[PULSE,0],glx_data_HC[PULSE,1],glx_data_HC[PULSE+1,0]]     
    x = np.hstack((np.linspace(pulse[0],pulse[1],num=10),[pulse[1]]*10,np.linspace(pulse[1],pulse[2],num=10),[pulse[2]]*10))
    plt.plot(x,y,'r')
    
#%% 
plt.figure(dpi=400)
y = np.hstack(( [20]*10,np.linspace(20,10,num=10),[10]*10,np.linspace(10,20,num=10) )) #plot the pulses between 10 and 20 on the y-axis (arbitraty numbers)
        
for PULSE in range(21): 
    pulse = [nlx_data[PULSE,0],nlx_data[PULSE,1],nlx_data[PULSE+1,0]]     
    x = np.hstack((np.linspace(pulse[0],pulse[1],num=10),[pulse[1]]*10,np.linspace(pulse[1],pulse[2],num=10),[pulse[2]]*10))
    plt.plot(x,y,'r')
    
    
#%% Plot some seconds of the sync channel to see what's going on

filenr = get_filenumber(params["sn_" + region],folder)
catgtfolder = folder + 'neuropixels/' #glob(folder + "processed/catgt*")[0]
glx_data = spikeGLX.Glx(Path(glob(catgtfolder + "/*.imec" + str(filenr) + "."+Type+".bin")[0]))
sync_channel = glx_data.data[384, :]
#plt.plot(np.linspace(1456,1462,num=180000),sync_channel[1456*30000:1462*30000])
plt.plot(np.linspace(0,100,num=250000),sync_channel[0*2500:100*2500])

#plt.plot(np.linspace(0,100,num=250000),sync_channel[0*2500:100*2500])nlx_data
#%%

import fklab.io.neuralynx as nlx
events = nlx.NlxOpen(folder+'/neuralynx/Events.nev')
eventstrings = events.data.eventstring[:]
eventtimes = events.data.time[:]

soundstrings = [b'Correct arm',b'Incorrect arm',b'Arm 4']
deletetimes=[]
for S in soundstrings:
    deletetimes.append( np.flatnonzero([I==S for I in eventstrings]) )
deletetimes=np.hstack(deletetimes)
possiblestrings = [b'TTL Input on AcqSystem1_0 board 0 port 0 value (0x0040).',
                   b'TTL Input on AcqSystem1_0 board 0 port 0 value (0x0000).',
                   b'TTL Input on AcqSystem1_0 board 0 port 1 value (0x0080).',
                   b'TTL Input on AcqSystem1_0 board 0 port 1 value (0x0080).' ,
                   b'Correct arm']

upstates = events.data.time[ [eventstrings[I]==possiblestrings[0] for I in range(len(eventstrings))] ]
downstates = events.data.time[ [eventstrings[I]==possiblestrings[1] for I in range(len(eventstrings))] ]

nlxpulses = np.vstack(( np.hstack(upstates), np.hstack(downstates) )) - events.data.time[0]
