#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 31 15:52:17 2022

@author: hanna
"""
import fklab.decode  # finally, import the decoding tools
import fklab.geometry.shapes  # to recognize YAML representations of shapes
import fklab.segments  # import utilities to wpork with time segments
import fklab.utilities.yaml as yaml  # import tools to parse YAML
import numpy as np
import pandas as pd
import fklab.geometry.shapes
import functions.utilities as utilities
from glob import glob
import h5py 

#%% Set parameters
armlength=60
animals = ["Andy","Collin","Dave","Eric","Felix","Ignacio"] 

for animal in animals:

    params = utilities.get_parameters(animal)
    
    for SESSION in range(len(params['Alldates'])):
    
        folders, folder = utilities.concatenate_sessions(SESSION, params)
        
        # get the trialtimes
        trialtimes = pd.read_csv(glob(folder + "processed/trialtimes*")[0])
        trials = utilities.get_trials(trialtimes,folders) #get the right trial times with neuralynx timestamps
        
        ## Maze data (amaze output)
        with open(folders[0] + "processed/epochs/plusmaze.yaml", "r") as file: 
            plusmaze = yaml.unsafe_load(file)
        
        #get the different nodes from the yaml file
        P1=plusmaze["maze"]["shapes"]["P1"]["shape"].center
        P2=plusmaze["maze"]["shapes"]["P2"]["shape"].center
        P3=plusmaze["maze"]["shapes"]["P3"]["shape"].center
        P4=plusmaze["maze"]["shapes"]["P4"]["shape"].center
        C=plusmaze["maze"]["shapes"]["Center"]["shape"].center
        
        nodes = np.vstack(( P1,C,P2,P3,P4 ))
        
        maze = fklab.geometry.shapes.graph(
            [fklab.geometry.shapes.polyline( [P1,C], forced_length=armlength),
             fklab.geometry.shapes.polyline( [C,P2], forced_length=armlength),
             fklab.geometry.shapes.polyline( [P3,C], forced_length=armlength),
             fklab.geometry.shapes.polyline( [C,P4], forced_length=armlength)],
            nodes = nodes)
        
        #% save this maze in the processed folder
        with open(folder + "processed/graph_maze.yaml", "w") as file: 
              yaml.dump(maze,file)  
              
        ## Behavioral data (localize output)
        positionhdf = "processed/epochs/training/position.hdf5"
        behavior = [ h5py.File(folder + positionhdf, "r") for folder in folders if glob(folder + positionhdf) ]
        behavior_time = np.hstack([behavior[FOLDER]["time"][:] for FOLDER in range(len(behavior))])
        xypos = np.vstack([behavior[FOLDER]["position"][:] for FOLDER in range(len(behavior))])

        linear_pos = maze.point2path(xypos)[0]

        #save the linear position for this session
        with h5py.File(folder+'processed/linear_pos.hdf5', 'w') as h5f: 
            h5f.create_dataset('linear_pos', data=linear_pos)