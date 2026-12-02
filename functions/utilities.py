from glob import glob
from pathlib import Path
import sys, os
import scipy.signal as scipysignal
#import fklab.decode_tools
import numpy as np
import yaml
from fklab.io import spikeGLX
from spikeinterface.extractors import read_spikeglx
from sklearn.isotonic import IsotonicRegression
from fklab.io.neuralynx.nlx_sync import nlx_start_recording_time
import fklab.signals.filter.filter as fklabfilter
import fklab.signals.ripple as ripple
import gc
import fklab.segments
import math
from fklab.signals.time_alignment import TimeAlignment
import matplotlib.pyplot as plt
import cv2
import scipy
import pandas as pd
import fklab.statistics.circular.circular as circstats
#import h5py 
import pickle
import scipy.stats as scistats
import fklab.radon as radon
import fklab.statistics.distances
from math import sin, cos
import fklab.statistics.information as fklabinfo
#from functools import reduce
import operator
import re
#import random
#from scipy.stats import vonmises

import itertools
import fklab.events
import fklab.decode_tools
import fklab.ratemap
#import fklab.ratemap.kde
import fklab.statistics.information
import fklab.statistics.core

# from compressed_kde.decode import Stimulus
# from compressed_kde.decode import Decoder
# from compressed_kde.decode import PoissonLikelihood


def get_parameters(animal):

    with open("configs/config.yaml", "r") as file:
        config = yaml.unsafe_load(file)

    return config[animal]

def get_decodingsettings(region): #HC or PFC

    with open("configs/decodingsettings.yaml", "r") as file:
        settings = yaml.unsafe_load(file)

    return settings[region]

def get_trials(trialtimes,folders,**kwargs):
    
    # neuralynx starting timestamp(s) - align everything to this
    nlx_starttimes = [nlx_start_recording_time(Path(folders[FOLDER] + "neuralynx/Events.nev"))
                      for FOLDER in range(len(folders))]

    sessionnumbers = (trialtimes["Session"][:].values if "Session" in trialtimes.keys()
                      else np.zeros(len(trialtimes)).astype(int))

    kwd = {
    "behavior_time",
    "Areas",
    "indextype" #awake or ITI
    }
    if len(kwargs.keys()):
        if not kwd.issubset(set(kwargs.keys())):
            raise ValueError("We are missing some keyword arguments")
        else:
            behavior_time = kwargs['behavior_time']
            Areas = kwargs['Areas']
            indextype = kwargs['indextype']
        
        if indextype == 'awake':
            trialindex=np.arange(len(trialtimes)) #for awake, take all trials
        elif indextype == 'ITI': #for ITI's, the last trial of the session (or of the interrupted session) doesn't have an ITI
            indexborders = np.hstack(( -1,np.flatnonzero(np.diff(sessionnumbers)),len(trialtimes)-1 ))   
            trialindex = np.hstack( [ np.arange(indexborders[BOR]+1,indexborders[BOR+1]) for BOR in range(len(indexborders)-1) ] )

        offsets = np.hstack( [nlx_starttimes[sessionnumbers[TRIAL]] for TRIAL in trialindex] )
        temptrials = []
        for TRIAL in trialindex:
            offset = nlx_starttimes[sessionnumbers[TRIAL]]
            
            if indextype=='awake':
                starttime = trialtimes['Begin_s'][TRIAL]+offset #start of this trial
                endtime = trialtimes['End_s'][TRIAL]+offset #until the beginning of the next trial
                #add seconds to the end of the trial until the end platform is no longer tracked (max 10 extra seconds)
                endrow = np.argmin( abs((endtime+10) - behavior_time) )
                lastplatform = np.flatnonzero( ['Platform' in str(Areas[AREA]) for AREA in range(endrow) ])
                extend = behavior_time[lastplatform[-1]]
                endtime = extend if extend>endtime else endtime
            elif indextype=='ITI':
                starttime = trialtimes['End_s'][TRIAL]+offset #end of the last trial
                #add seconds to the end of the trial until the end platform is no longer tracked (max 10 extra seconds)
                startrow = np.argmin( abs((starttime+10) - behavior_time) )
                lastplatform = np.flatnonzero( ['Platform' in str(Areas[AREA]) for AREA in range(startrow) ])
                extend = behavior_time[lastplatform[-1]]
                starttime = extend if extend>starttime else starttime
                endtime = trialtimes['Begin_s'][TRIAL+1]+offset #until the beginning of the next trial
                if 'timecutoff' in kwargs.keys():
                    timecutoff = kwargs['timecutoff']
                    if (endtime-starttime)>timecutoff:
                         endtime = starttime + timecutoff #cut off until 45 seconds, to make the trial times equal between correct and incorrect trials
            temptrials.append( np.hstack((starttime,endtime)) )
    else: #if no other arguments were given, use the non-extended times
        offsets = [nlx_starttimes[sessionnumbers[TRIAL]] for TRIAL in range(len(trialtimes))]
        temptrials = np.hstack(( np.vstack(trialtimes["Begin_s"].values)+np.vstack(offsets), np.vstack(trialtimes["End_s"].values)+np.vstack(offsets) ))
        
    trialsNLX = fklab.segments.Segment(temptrials)
    #trials = fklab.segments.Segment(temptrials - np.vstack(offsets))

    return trialsNLX #,trials

def get_filenumber(serialn, folder):
    
    metapathnames = glob(folder + "neuropixels/*.ap.meta")
    serialnumbers = [spikeGLX.readMeta(Path(file))["imDatPrb_sn"] for file in metapathnames]
    filenr = int(np.flatnonzero([SN == serialn for SN in serialnumbers])) # probe 1 or probe 0

    return filenr

def get_glx_info(params,region,folders,**kwargs):
    
    """optional input: Type ('ap' or 'lf') - default is ap """
    if len(kwargs.values())>0:
        Type = kwargs['Type']
    else:
        Type = 'ap'
    # get the metafiles from neuropixels so we know how many samples were in each recording (only important for concatenated sessions)
    metapathnames = glob(folders[0] + "neuropixels/*."+Type+".meta")
    serialnumbers = [spikeGLX.readMeta(Path(file))["imDatPrb_sn"] for file in metapathnames]
    filenr = int(np.flatnonzero([SN == params["sn_"+region] for SN in serialnumbers]))  # probe 1 or probe 0
    filetimesecs = [spikeGLX.readMeta(Path(glob(folder + "neuropixels/*" + str(filenr) + "."+Type+".meta")[0]))["fileTimeSecs"] for folder in folders ]
    glx_recordingtimes = np.cumsum(np.hstack((0, np.hstack(filetimesecs).astype(float))))
    fs_glx = int(spikeGLX.readMeta(Path(metapathnames[0]))["imSampRate"])

    return filenr,fs_glx,glx_recordingtimes

def compute_slope_coefficients(window_size, order, derivative_order):
    """

    Value computed by Hugo:
        window size: 4
        order: 1
        derivative order: 1

    Load the weights in a FIR Filter - https://fr.wikipedia.org/wiki/Algorithme_de_Savitzky-Golay
    """
    weights = np.zeros(2 * window_size + 1)

    for w in range(len(weights)):
        for ord in range(order):
            weights[w] += (
                (2 * ord + 1)
                * (
                    compute_generalized_factorial(2 * window_size, ord)
                    / compute_generalized_factorial(2 * window_size + ord + 1, ord + 1)
                )
                * compute_gram_polynomial(w - window_size, window_size, ord, 0)
                * compute_gram_polynomial(window_size, window_size, ord, derivative_order)
            )

    return weights

def compute_generalized_factorial(a, b):
    gf = 1.0
    for j in range(a - b + 1, a):
        gf *= j
    return gf

def compute_gram_polynomial(i, m, k, s):
    if k > 0:
        return (4.0 * k - 2.0) / (k * (2.0 * m - k + 1.0)) * (
            i * compute_gram_polynomial(i, m, k - 1, s)
            + s * compute_gram_polynomial(i, m, k - 1, s - 1)
        ) - ((k - 1.0) * (2.0 * m + k)) / (
            k * (2.0 * m - k + 1.0)
        ) * compute_gram_polynomial(
            i, m, k - 2, s
        )
    elif k == 0 and s == 0:
        return 0.0
    else:
        return 1.0

def concatenate_sessions(session, params):
    date = params["Alldates"][session]
    folder = params["topfolder"]
    allfolders = glob(folder + "/*/")
    if "concat" in date:
        tempfolders = [s for s in allfolders if date[0:-6] in s]  # the list of folders with this date
        folders = np.sort(tempfolders)[0:-1]  # the list of folders except for the concat folder
        folder = np.sort(tempfolders)[-1]  # the concat folder
    else:
        folders = [ s for s in allfolders if date in s]  # the list of folders (is only one in non-concat sessions)
        folder = folders[ 0 ]  # the folder of the current session (where to find the trialtimes and spikesorting results)

    return folders, folder

def decoder_build_factory(**kwargs):

    kwd = {
        "stimulus_space",
        "grid",
        "stimulus_duration",
        "compression",
        "stimulus",
        "stimulus_time",
        "event_time",
        "event_stimulus",
        "event_data",
        "event_space",
    }

    if not kwd.issubset(set(kwargs.keys())):
        raise ValueError("We are missing some keyword arguments")

    def fcn(epochs):

        # first create a Stimulus object that represents the stimulus probability density
        stim = Stimulus(
            kwargs["stimulus_space"],
            kwargs["grid"],
            kwargs["stimulus_duration"],
            kwargs["compression"],
        )
        stim.add_stimuli(kwargs["stimulus"][epochs.contains(kwargs["stimulus_time"])[0]])

        # then build the likelihoods for each of the sources (tetrodes)
        likelihoods = []
        for event_time, event_stimulus, event_data in zip(
            kwargs["event_time"], kwargs["event_stimulus"], kwargs["event_data"]
        ):
            selection = epochs.contains(event_time)[
                0
            ]  # select events within training epochs
            L = PoissonLikelihood(kwargs["event_space"], stim)
            L.add_events(
                np.concatenate((event_data[selection], event_stimulus[selection]), axis=1)
            )
            likelihoods.append(L)

        # build decoder from likelihoods
        decoder = Decoder(likelihoods, [])

        return decoder

    return fcn


def data_build_factory(**kwargs):

    kwd = {"decode_bin", "event_time", "event_data"}

    if not kwd.issubset(set(kwargs.keys())):
        raise ValueError("We are missing some keyword arguments")

    def fcn(epochs):

        # split epochs into smaller bins for decoding
        decode_segments = epochs.split(size=kwargs["decode_bin"])
        bins = [decode_segments.contains(x, expand=True)[2] for x in kwargs["event_time"]]

        # extract event data for each decoding bin
        data = [
            [
                np.zeros((0, x.shape[1]))
                if len(b[s]) == 1 and b[s][0] == -1
                else x[b[s], :]
                for x, b in zip(kwargs["event_data"], bins)
            ]
            for s in range(len(decode_segments))
        ]

        return decode_segments, data

    return fcn


def ecdf(x):
    return np.sort(x), np.arange(1, len(x) + 1, dtype=np.float) / len(x)

#temporarily disable prints, as the spikeGLXExtractor always prints the nChan and nFileSamp
class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout
        
def get_channel_depth(chan,path,filenr):
    with HiddenPrints():
        recording = read_spikeglx(folder_path=path,stream_id='imec'+str(filenr)+'.ap')
    
    id_strings = np.vstack(recording.get_channel_ids())
    channel_ids = np.hstack( [ int(re.search(r'\d+', string[0][-3:]).group()) for string in id_strings ] )
    chan_index=np.flatnonzero(channel_ids==chan)
    channel_depth = recording.get_channel_locations()[chan_index,1]

    return channel_depth

def get_areas(maze,xypos,size=40):
    
    """
    inputs:
        - maze: the maze.yaml loaded from amaze
        - xypos: the x and y posisionts loaded from localize
        - size (optional): the sizes of the platforms. If not specified, the default
        values of 40 is used.'Amaze' can also be passed here to use the sizes of the amaze shapes.
    outputs:
        - Areas: a vector the same length as xypos, with the maze area corresponding to each tracked position
    """
        
    Mazeareas = ['P1','P2','P3','P4','Center']
    areanames = ['Platform1','Platform2','Platform3','Platform4','Center']
    centers = [maze["maze"]["shapes"][A]["shape"].center for A in Mazeareas]

    #if the size is of the platforms is not given, use the default size of 40
    if size == 'Amaze': #if specified, use the sizes from amaze
        sizes = [np.min(maze["maze"]["shapes"][A]["shape"].size) for A in Mazeareas]
    else:
        sizes = [[size] for A in Mazeareas] #use a fixed size so that it's the same for all sessions
        
    densitymap = 50
    linranges = [[ARM] * densitymap for ARM in range(1,5)]
    linranges = np.hstack(linranges)
    xyranges = np.zeros((densitymap*4,2))
    for ARM in range(4):
        PlatformCenter = maze['maze']['shapes']['P'+str(ARM+1)]['shape'].center
        Centercenter = maze['maze']['shapes']['Center']['shape'].center
        #get 100 equally spaced points between the platform and the center to map the tracked positions onto
        if ARM == 0 or ARM == 2: #these are the start arms 
            xyranges[ARM*densitymap:(ARM+1)*densitymap,0] = np.linspace(PlatformCenter[0],Centercenter[0],num=densitymap,endpoint=False) # the x range between platform and center
            xyranges[ARM*densitymap:(ARM+1)*densitymap,1] = np.linspace(PlatformCenter[1],Centercenter[1],num=densitymap,endpoint=False) # the y range between platform and center
        elif ARM ==1 or ARM == 3: #these are the end arms  
            xyranges[ARM*densitymap:(ARM+1)*densitymap,0] = np.linspace(Centercenter[0],PlatformCenter[0],num=densitymap,endpoint=False) # the x range between center and platform
            xyranges[ARM*densitymap:(ARM+1)*densitymap,1] = np.linspace(Centercenter[1],PlatformCenter[1],num=densitymap,endpoint=False) # the y range between center and platform

    Areas = [[np.nan] for N in range(len(xypos))]
    for POS in range(len(xypos)):
        if ~np.isnan(xypos[POS,0]):
            distance = [ np.sqrt( (xypos[POS,0]-centers[A][0])**2 +  (xypos[POS,1]-centers[A][1])**2 ) for A in range(len(Mazeareas)) ]
            foundarea=np.flatnonzero(np.vstack(distance)<np.vstack(sizes))
            if len(foundarea)==1:
                Areas[POS]=areanames[int(foundarea)]
            else:
                #find the closest point to the tracked position in the xyranges variable
                closestpoint = np.argwhere(np.sqrt((xypos[POS,0]-xyranges[:,0])**2 + (xypos[POS,1]-xyranges[:,1])**2)==np.min(np.sqrt((xypos[POS,0]-xyranges[:,0])**2 + (xypos[POS,1]-xyranges[:,1])**2)))
                armnr=linranges[int(closestpoint[0])]
                Areas[POS]='Arm'+str(armnr)
                
    Areas = np.vstack(Areas) 
    
    return Areas

def isotonic_line_fitting(posterior,time_vector,grid_vector_lims,weights_threshold=[0,0]):
    
    scores = []
    plottedlines=[]
    weights=[]
    increasingparams=[True,False] #make the model once increasing and once decreasing
    
    for TRAJEC in range(len(grid_vector_lims)):
        newposterior = posterior[:,grid_vector_lims[TRAJEC]] #select only the posterior probabilities within this trajectory
        MAPs = np.argmax(newposterior,axis=1)
        weighttraject = np.max(newposterior,axis=1)
        for IN in increasingparams: #make the model once increasing and once decreasing
            model = IsotonicRegression(increasing=IN).fit(time_vector,MAPs,weighttraject) #, out_of_bounds='clip')
            scores.append( model.score(time_vector,MAPs) )
            weights.append( np.mean( weighttraject) )
            plottedlines.append( model.predict(time_vector) )
            
    TRAJEC = np.argmax(np.vstack(scores)*np.vstack(weights))
    score = scores[TRAJEC]
    weight = weights[TRAJEC]
    plottedline = plottedlines[TRAJEC]
    true_trajectories = [0,0,1,1,2,2,3,3] #the true trajectory numbers, when taking out the forward and reverse options
    TRAJEC = true_trajectories[TRAJEC]
    
    return TRAJEC, score,weight, plottedline


def radon_line_fitting(posterior,time_vector,grid_vector_lims,weights_threshold=[0,0]):
    
    scores = []
    plottedlines=[]
    weights=[]

    for TRAJEC in range(len(grid_vector_lims)):
        newposterior = posterior[:,grid_vector_lims[TRAJEC]] #select only the posterior probabilities within this trajectory
        newposterior = fklab.radon.local_integrate( newposterior, n=3, axis=1)
        
        weighttraject = np.max(newposterior,axis=1)
        keepbins = np.flatnonzero(weighttraject>weights_threshold[1])
        if len(keepbins)<weights_threshold[0]:
            scores.append( 0 )
            weights.append( np.mean( weighttraject) )
            plottedlines.append( [np.nan] * len(time_vector) )
        else:
            pos_bins = np.arange(len(grid_vector_lims[TRAJEC])+1) #change the positions so that they are just 1-N (a jump from 60 to 180 for example, should just be +1)
            pos_vector = (pos_bins[0:-1] + pos_bins[1:])/2.
            r = radon.RadonTransform( interpolation='Linear', constraint='X', pad='Median'  ) #oversampling=8, 
            (slope, intercept), score, (_, _, _, _, _), _ = r.fit_line( newposterior, x=time_vector, y = pos_vector)
            plottedline = time_vector * slope + intercept
            #plottedline = np.delete(plottedline, np.vstack((np.argwhere(plottedline>pos_vector[-1]),np.argwhere(plottedline<0) )) ) #delete the outer limits
            
            scores.append( score )
            plottedlines.append( plottedline )
            weights.append( np.mean( weighttraject) )
            
    TRAJEC = np.argmax(np.vstack(scores)*np.vstack(weights))
    score = scores[TRAJEC]
    weight = weights[TRAJEC]
    plottedline = plottedlines[TRAJEC]
    
    return TRAJEC,score,weight,plottedline

def get_turningpoint(xypostrial, areastrial,timetrial):
    
    turningpoint=[]
    #the turningpoint is defined as the point in between entering the center and exiting the center
    #where the distance to the end is decreasing and continues to decrease
    endpos = xypostrial[ np.flatnonzero(~np.isnan(xypostrial[:,0]))[-1], : ]
    
    areascenter = np.flatnonzero(areastrial=="Center")
    xyc = xypostrial[areascenter[0]:areascenter[-1]+1,:]
    distancetoend=np.zeros(len(areascenter))
    for POS in range(len(areascenter)):
        distancetoend[POS] = np.sqrt( (xyc[POS,0]-endpos[0])**2 + (xyc[POS,1]-endpos[1])**2 )
    decreasingsegments = fklab.segments.segment.Segment.fromlogical( np.diff(distancetoend)<=0 )
    if len(decreasingsegments)>0:
        turningpoint = decreasingsegments[-1].start
        turningpoint = timetrial[turningpoint+areascenter[0]]
    
    return turningpoint

def contrast_frequency_bands(
    signal, fs, target = [160,225], contrast = [[100,140],[250,400]],
    weights = None, kind='power', transition_width="10%", smooth=0.01
):
    
    if not isinstance(signal, (list, tuple)):
        signal = [signal]
    
    signal = [y[:,None] if y.ndim==1 else y for y in signal]
    
    # filter signal
    y = [
        np.dstack(
            [
                fklabfilter.apply_filter(
                    x, band, fs=fs, axis=0,
                    transition_width=transition_width
                )
                for band in [target] + contrast
            ]
        )
        for x in signal
    ]
        
    if kind=='power':
        y = [k**2 for k in y]
    elif kind=='power x frequency':
        fcenter = np.array([(a+b)/2 for a,b in [target] + contrast])[None,None,:]
        y = [(k**2) * fcenter for k in y]
    elif kind=='envelope':
        y = [np.abs(scipysignal.hilbert(k, axis=0)) for k in y]
    else:
        raise ValueError("Unknown value for kind argument.")
    
    if weights is None:
        weights = np.ones(len(contrast))/len(contrast)
    
    y = [k[:,:,0] - np.average(k[:,:,1:], axis=2, weights=weights) for k in y]
    
    if not smooth is None:
        y = [fklab.signals.smooth.smooth1d(k, axis=0, delta=1.0 / fs, bandwidth=smooth) for k in y]
    
    contrast_signal = np.mean(np.concatenate(y, axis=1), axis=1)
    
    return contrast_signal

        
def ripple_detection_contrast(glx_data,channames,trialsNLX,ta,fs_glx,duration_threshold,**kwargs):
        """ inputs:
            glx_data - the data for detecting ripples (opened with spikeGLX.Glx() ) - can be lf or ap
            channames - the list of channel names to detect the ripples on
            trialsNLX - the trials in neuralynx time (as a segment)
            ta        - the time alignment file(s)
            fs_glx    - the sampling rate (30000 for ap and 2500 for lf)
            duration threshold - minimum duration for the ripples (usually 0.03, or 0.1 for replay)
            
            sessionnumbers(optional) - must be added if the time aligment file is more than one file long,
                                        and should contain the indexing of the time alignment file per trial
            
            """
        threshold = kwargs['threshold'] if 'threshold' in kwargs.keys() else [0.5, 7] #use the threshold of 0.5 and 7 as a default    
        #if len(kwargs.keys()):
        if 'sessionnumbers' in kwargs.keys() and 'glx_recordingtimes' in kwargs.keys():
                sessionnumbers = kwargs['sessionnumbers']
                glx_recordingtimes = kwargs['glx_recordingtimes']
                # get the right time ranges per trial
                timerange = []
                for TRIAL in range(len(trialsNLX)):
                    tr = ta[sessionnumbers[TRIAL]].time_map("npx", [trialsNLX.start[TRIAL], trialsNLX.stop[TRIAL]],interpolate_gap=True)  # time range in neuropixels time
                    timerange.append( tr + glx_recordingtimes[sessionnumbers[TRIAL]] )
                
        else:
            timerange = [ ta.time_map("npx", [trialsNLX.start[TRIAL], trialsNLX.stop[TRIAL]],interpolate_gap=True)
                         for TRIAL in range(len(trialsNLX))]
            
        #open the HC data for this epoch (for the whole session)
        HC_epoch_data=[]
        HC_epoch_time=[]
        contrast_signal=[]
        for TRIAL in range(len(trialsNLX)):
            if ~np.isnan(timerange[TRIAL]).all():
                HC_epoch_data.append( glx_data.get_data(channel_index=channames[0], time_range=timerange[TRIAL])[0] ) 
                HC_epoch_time.append( np.arange(0, len(HC_epoch_data[TRIAL])) / fs_glx + trialsNLX.start[TRIAL] )
                contrast_signal.append( contrast_frequency_bands(HC_epoch_data[TRIAL],fs=fs_glx,kind='power') )
            else:
                HC_epoch_data.append( [] )
                HC_epoch_time.append( [] )
                contrast_signal.append( [] )
                
        contrast_threshold = fklab.signals.core.compute_threshold(
        np.concatenate(HC_epoch_time),
        np.concatenate(contrast_signal),
        threshold = threshold,
        kind='median mad')
        
        contrast_ripples = [
        fklab.signals.core.detect_mountains(
            contrast_signal[TRIAL], HC_epoch_time[TRIAL], low=contrast_threshold[0], high=contrast_threshold[1], 
            allowable_gap = 0.02, minimum_duration=duration_threshold) for TRIAL in range(len(trialsNLX))]

        return contrast_ripples
    
    
def ripple_detection(glx_data,channames,trialsNLX,ta,fs_glx,glx_recordingtimes,sessionnumbers,duration_threshold):
    
        # loop through all trials to get the ripples times
        test_epochs=[]
        for TRIAL in range(len(trialsNLX)):
            timerange = ta[sessionnumbers[TRIAL]].time_map("npx", [trialsNLX.start[TRIAL], trialsNLX.stop[TRIAL]],interpolate_gap=True)  # time range in neuropixels time
            timerange = timerange + glx_recordingtimes[sessionnumbers[TRIAL]]

            # open the HC data for this epoch
            if len(np.flatnonzero(np.isnan(timerange)))>0:
                print('Missing data trial '+str(TRIAL))
            else:
                
                HC_epoch_data = glx_data.get_data(channel_index=channames, time_range=timerange)
                filtered = [ fklabfilter.apply_filter(HC_epoch_data[CHAN], [160, 225], fs=fs_glx) for CHAN in range(len(HC_epoch_data)) ]
                HC_time = np.arange(0, len(filtered[0])) / fs_glx + trialsNLX.start[TRIAL]
                
                (_, _), ripple_segments, (_,_) = ripple.detect_ripples(HC_time,np.vstack(filtered),axis=-1,isenvelope=False,isfiltered=True,segments=None,threshold=[0.5, 7],
                threshold_kind="median",allowable_gap=0.02,minimum_duration=0.03,filter_options={},smooth_options={})

                del HC_epoch_data,filtered,HC_time
                gc.collect()
                test_epochs.append(ripple_segments)

        return test_epochs

def ripple_detection_onethreshold(glx_data,channames,trialsNLX,ta,fs_glx,glx_recordingtimes,sessionnumbers,duration_threshold):
    
        # get the right time ranges per trial
        timerange = [ ta[sessionnumbers[TRIAL]].time_map("npx", [trialsNLX.start[TRIAL], trialsNLX.stop[TRIAL]],interpolate_gap=True)
                     for TRIAL in range(len(trialsNLX))]
        #find and remove trials that have Nans in the time alignment
        nonans = np.flatnonzero(~np.isnan(np.vstack(timerange)[:,0]))
        if len(nonans)!=len(trialsNLX):
            print('Nans in time alignment of '+str(int(len(np.flatnonzero(np.isnan(timerange)))/2))+' trials')
        timerange = np.vstack(timerange)[nonans,:]
        trialsNLX = trialsNLX[nonans]
        
        #open the HC data for this epoch (for the whole session)
        #HC_epoch_data = [ np.mean(glx_data.get_data(channel_index=channames, time_range=timerange[TRIAL]),axis=0) for TRIAL in range(len(trialsNLX))] 
        #HC_epoch_data = [ glx_data.get_data(channel_index=channames, time_range=timerange[TRIAL,:]) for TRIAL in range(len(trialsNLX))] 
        HC_epoch_data = [glx_data.get_data(channel_index=channames[0], time_range=timerange[TRIAL])[0] for TRIAL in range(len(trialsNLX))] 
        HC_epoch_time = [ np.linspace(timerange[TRIAL][0],timerange[TRIAL][1],num=len(HC_epoch_data[TRIAL])) for TRIAL in range(len(trialsNLX))]
        nlx_time = [ ta[sessionnumbers[TRIAL]].time_map("nlx", HC_epoch_time[TRIAL],interpolate_gap=True) for TRIAL in range(len(trialsNLX)) ]
        
        filtered = [fklabfilter.apply_filter(HC_epoch_data[TRIAL], [160, 225], fs=fs_glx) for TRIAL in range(len(trialsNLX)) ]
        
        #filtered=[]
        #for TRIAL in range(len(trialsNLX)):
        #    filtered.append( np.vstack( [fklabfilter.apply_filter(HC_epoch_data[TRIAL][CHAN,:], [160, 225], fs=fs_glx) for CHAN in range(len(channames))] ) )
        """
        threshold = fklab.signals.core.compute_threshold(
        np.concatenate(HC_epoch_time),
        np.concatenate(filtered),
        threshold = [0.5, 5],
        kind='median mad')
        
        ripple_segments = [
        fklab.signals.core.detect_mountains(
            filtered[TRIAL], HC_epoch_time[TRIAL], low=threshold[0], high=threshold[1], 
            allowable_gap = 0.02, minimum_duration=duration_threshold) for TRIAL in range(len(trialsNLX))]
        """
        (_, _), ripple_segments, (_,_) = ripple.detect_ripples(        
                np.hstack(nlx_time),
                np.hstack(filtered),
                isenvelope=False,axis=-1,isfiltered=True,segments=trialsNLX,threshold=[0.5, 7],
                threshold_kind="median",allowable_gap=0.02,minimum_duration=duration_threshold,filter_options={},smooth_options={})
    
        return ripple_segments
    
def flipangle(startarm,endarm,angle,maze,plotexamples,**kwargs):
    
    """ inputs:
        - startarm : (integer) start arm on the maze - has to be 2 or 4
        - endarm   : (integer) end arm on the maze - has to be 1 or 3
        - angle    : (array) the head direction angle in radians
        - maze     : (amaze object) containing the areas 'P1','P2','P3','P4' and Center
        - plotexamples: (True or False) whether or not to plot some examples of the new angles
                if True, also add: 
        
        outputs:
        -   newangle : (array) the converted angles in degrees corrected for trajectory and maze
        -   interpretation: (list) the interpretation per angle (Front, Backwards, TowardsTaken, TowardsNontaken)
    """
    
    angle = [ math.degrees(A) for A in angle ]
        
    #adjust the angle according to the trajectory
    if startarm==3 and endarm==2: #trajectory 1, don't flip
        newangle = angle
    elif startarm==3 and endarm==4: #trajectory 2, first flip all, then flip left-right
        newangle = [ A-180 if A>180 else A+180 for A in angle ] #flip all
        newangle = [180-A if A<180 else 180-A+360  for A in newangle ] #flip l r
    elif startarm==1 and endarm==2: #trajectory 3, flip left right
        newangle = [ 180-A if A<180 else 180-A+360 for A in angle ] #flip l r
    elif startarm==1 and endarm==4:#trajectory 4, flip all
        newangle = [A-180 if A>180 else A+180 for A in angle ] #flip all
    
    #adjust the degrees according to how straight the maze is in the room
    Mazeareas = ['P1','P2','P3','P4']
    Platformcenters = [maze["maze"]["shapes"][A]["shape"].center for A in Mazeareas]
    Centercenter = maze['maze']['shapes']['Center']['shape'].center
    targetdegrees=[0,90,180,270] #arm 1, 2, 3 and 4 should be at approx 0,90,180 and 270 degrees respectively
    adddegrees=[]
    for P in range(len(Platformcenters)):
        radians = math.atan2(Centercenter[1]-Platformcenters[P][1], Centercenter[0]-Platformcenters[P][0])
        degrees = math.degrees(radians) if math.degrees(radians) >=0 else 360 + math.degrees(radians) 
        adddegrees.append( degrees )
    offset = np.mean( np.vstack(targetdegrees) - np.vstack(adddegrees) )
    newangle = newangle+offset
    
    #also return the interpretation of the new angle
    interpretation = []
    for A in newangle:
        if np.isnan(A):
            interpretation.append( 'NaN' )
        elif A>=45 and A<135:
            interpretation.append( 'TowardsNontaken' )
        elif A>=135 and A<225:
            interpretation.append( 'Front' )
        elif A>=225 and A<315:
            interpretation.append( 'TowardsTaken' )
        else:
            interpretation.append( 'Backwards' )
            
    if plotexamples==True:
        
        trialtime = kwargs['trialtime'] #a vector with lenght = length angle, with the times in nlx time
        folder = kwargs['folder']
        
        plotanglelimits = [45,135,225,315] - offset
        zerotime = nlx_start_recording_time(folder + "neuralynx/Events.nev")
                                     
        plotseconds = np.arange(trialtime[-1]-trialtime[0])
        for PLOT in plotseconds:
            
            row = np.argmin(abs((trialtime[0] + PLOT)-trialtime))
            #if ~np.isnan(newangle[row]):
            framesecond = trialtime[0]-zerotime + PLOT
            cam = cv2.VideoCapture(folder+"neuralynx/VT1.mpg")
            fps = cam.get(cv2.CAP_PROP_FPS) #frames per second
            frame_no = int(framesecond*fps)  #frame number
            cam.set(1,frame_no) #set the right frame
            ret, frame = cam.read() 
            plt.figure()           
            plt.imshow(frame)    

            for A in plotanglelimits:
                plt.axline(Centercenter, slope=np.tan(np.radians(A)), color='red',alpha=0.5)
                
            if np.isnan(newangle[row]):
                plt.title('Angle not found')
            else:
                plt.title('Angle: '+str(int(newangle[row]))+', '+interpretation[row])
                
            plt.show()
            
    return newangle,interpretation

def plot_exampleheaddirections(includeareas,Areas,behavior_time,xypos,headdir,plusmaze,trials,animal,folder):
    
    findareas = [ any( a == includeareas ) for a in Areas ]
    centersegments = fklab.segments.Segment.fromlogical( np.hstack(findareas), behavior_time )

    #plot the maze loaded from amaze
    PC = [ plusmaze['maze']['shapes']['P'+str(ARM+1)]['shape'].center for ARM in range(4) ]
    CC = plusmaze['maze']['shapes']['Center']['shape'].center
        
    for TRIAL in range(len(trials)):

        startrow = np.argmin(abs(behavior_time-trials.start[TRIAL]))
        endrow = np.argmin(abs(behavior_time-trials.stop[TRIAL]))
        
        tempareas = np.hstack(Areas[np.intersect1d(np.arange(startrow,endrow),np.argwhere(Areas.astype(str)!='nan'))] )
        armnumbers = [tempareas[s][-1] for s in range(len(tempareas)) if tempareas[s][-1].isdigit()]
        armnumbers = [ int(armnumbers[0]), int(armnumbers[-1]) ] #save the first and the last armnumber (startarm and goal arm), -1 to make the index start from 0
        
        possiblearms=[[1,3],[2,4]] #startarm 1 and 3, end arm 2 and 4
        if armnumbers[0] in possiblearms[0] and armnumbers[1] in possiblearms[1]: #exclude trials where the animal went straight or back
            plt.figure(dpi=400,figsize=(5,5))
            plt.title(animal+', trial '+str(TRIAL) )
            
            for ARM in range(len(PC)):
                plt.plot(np.linspace(PC[ARM][0],CC[0],num=50),np.linspace(PC[ARM][1],CC[1],num=50),color='grey',linestyle='--')
                
            plt.plot(xypos[startrow:endrow,0],xypos[startrow:endrow,1],'k',lw=2)
            
            #plot the start of trial in red
            trialcenters = centersegments.intersection(trials[TRIAL])
            for C in range(len(trialcenters)):
                startrow = np.argmin(abs(behavior_time-trialcenters.start[C]))
                endrow = np.argmin(abs(behavior_time-trialcenters.stop[C]))
                
                #plot the head direction
                downsampled_pos = np.arange(startrow,endrow,10)
                newangle,interpretation=flipangle(armnumbers[0],armnumbers[1],headdir[downsampled_pos],plusmaze,plotexamples=False,trialtime=behavior_time[downsampled_pos],folder=folder)
                for POS in range(len(downsampled_pos)):
                    pos = downsampled_pos[POS]
                    dx,dy = point_pos(xypos[pos,0], xypos[pos,0], d=50, rad=headdir[pos])
                    color='dimgrey'
                    if interpretation[POS]=='TowardsTaken':
                        color= 'peru'
                    elif interpretation[POS]=='TowardsNontaken':
                        color = 'saddlebrown'
                    plt.arrow(xypos[pos,0], xypos[pos,1], dx, dy, lw=1,width=1,head_width=7,head_length=5,color=color)
            
            plt.show()
    
def get_thetaphasepertrial(lfpregion,params,SESSION,sessionnumbers,trials):
    
    """ inputs:
        lfpregion  - (str) 'PFC' or 'HC' - region of which to check the theta phase
        params     - (dict) parameters of this animal
        SESSION    - (int) session number (of all dates)
        sesionnumbers - (array) array of size N trials with all zeros in case of non-concatenated files, and otherwise the sessionnumbers per trial
        trials     - (segment) the trials in nlx time

        outputs:
        theta_time - (list) list of size N trials, with in each trial the timestamps
        theta_phase - (list)  list of size N trials, with in each trial the theta phase (-pi to pi)
        """
        
    date = params["Alldates"][SESSION]
    folders, folder = concatenate_sessions(SESSION, params)
    
    channame = params['channames_ripples'][0] if lfpregion=='HC' else params['channames_PFC'][0]
    
    # Neuropixels data for ripple detection - get the file nr (probe 0 or probe 1), the sampling rate, and the total recording time per folder (in case of concatenated sessions)
    filenr,fs_glx,glx_recordingtimes = get_glx_info(params,region=lfpregion,folders=folders,Type="ap")
    catgtfolder = folder + "neuropixels" if "concat" in date else glob(folder + "processed/catgt*")[0]
    glx_data = spikeGLX.Glx(Path(glob(catgtfolder+"/*.imec" + str(filenr) + ".ap.bin")[0]))

    ta = [TimeAlignment.load(f + "/processed/time_alignment_ap_"+lfpregion+".h5") for f in folders ]
  
    theta_time=[[] for N in range(len(trials)) ] #one list for each trial
    theta_phase=[[] for N in range(len(trials)) ]

    for TRIAL in range(len(trials)):
        # get the right time ranges per trial in neuropixels time
        tr = ta[int(sessionnumbers[TRIAL])].time_map("npx", [trials.start[TRIAL], trials.stop[TRIAL]],interpolate_gap=True)  # time range in neuropixels time
        timerange = tr + glx_recordingtimes[int(sessionnumbers[TRIAL])] #in case of concatenated sessions, add the recording time, otherwise, add 0
        
        if len(np.flatnonzero(np.isnan(timerange)))==0: #there should be no NaNs in the time alignment for this trial
            
            LFP_epoch_data = glx_data.get_data(channel_index=channame, time_range=timerange)[0] #open the lfp data
            if len(LFP_epoch_data)>0:
                theta = fklabfilter.apply_filter(LFP_epoch_data, band="theta", fs=fs_glx) # filter in theta band
    
                theta_phase[TRIAL] = np.angle( scipysignal.hilbert(theta) ) # compute phase
                theta_time[TRIAL] = np.arange(0, len(theta_phase[TRIAL])) / fs_glx + trials.start[TRIAL]

    return theta_time,theta_phase

def get_thetaphasepertrial_raw(lfpregion,params,SESSION,sessionnumbers,trials):
    
    """ inputs:
        lfpregion  - (str) 'PFC' or 'HC' - region of which to check the theta phase
        params     - (dict) parameters of this animal
        SESSION    - (int) session number (of all dates)
        sesionnumbers - (array) array of size N trials with all zeros in case of non-concatenated files, and otherwise the sessionnumbers per trial
        trials     - (segment) the trials in nlx time

        outputs:
        theta_time - (list) list of size N trials, with in each trial the timestamps
        theta_phase - (list)  Filtered theta, but not in angles
        raw - (list) the unfiltered LFP
        """
        
    date = params["Alldates"][SESSION]
    folders, folder = concatenate_sessions(SESSION, params)
    
    channame = params['channames_ripples'][0] if lfpregion=='HC' else params['channames_PFC'][0]
    
    # Neuropixels data for ripple detection - get the file nr (probe 0 or probe 1), the sampling rate, and the total recording time per folder (in case of concatenated sessions)
    filenr,fs_glx,glx_recordingtimes = get_glx_info(params,region=lfpregion,folders=folders,Type="ap")
    catgtfolder = folder + "neuropixels" if "concat" in date else glob(folder + "processed/catgt*")[0]
    glx_data = spikeGLX.Glx(Path(glob(catgtfolder+"/*.imec" + str(filenr) + ".ap.bin")[0]))

    ta = [TimeAlignment.load(f + "/processed/time_alignment_ap_"+lfpregion+".h5") for f in folders ]
  
    theta_time=[[] for N in range(len(trials)) ] #one list for each trial
    theta_phase=[[] for N in range(len(trials)) ]
    raw=[[] for N in range(len(trials)) ]

    for TRIAL in range(len(trials)):
        # get the right time ranges per trial in neuropixels time
        tr = ta[int(sessionnumbers[TRIAL])].time_map("npx", [trials.start[TRIAL], trials.stop[TRIAL]],interpolate_gap=True)  # time range in neuropixels time
        timerange = tr + glx_recordingtimes[int(sessionnumbers[TRIAL])] #in case of concatenated sessions, add the recording time, otherwise, add 0
        
        if len(np.flatnonzero(np.isnan(timerange)))==0: #there should be no NaNs in the time alignment for this trial
            
            LFP_epoch_data = glx_data.get_data(channel_index=channame, time_range=timerange)[0] #open the lfp data
            if len(LFP_epoch_data)>0:
                theta = fklabfilter.apply_filter(LFP_epoch_data, band="theta", fs=fs_glx) # filter in theta band
    
                theta_phase[TRIAL] = theta # compute phase
                raw[TRIAL] = LFP_epoch_data
                theta_time[TRIAL] = np.arange(0, len(theta_phase[TRIAL])) / fs_glx + trials.start[TRIAL]

    return theta_time,theta_phase,raw

def _complex_mean(alpha, w=None, axis=None, axial_correction=1):
    if w is None:
        w = np.ones_like(alpha)
    alpha = np.asarray(alpha)

    assert w.shape == alpha.shape, "Dimensions of data " + str(alpha.shape) \
                                   + " and w " + \
        str(w.shape) + " do not match!"

    return ((w * np.exp(1j * alpha * axial_correction)).sum(axis=axis) /
            np.sum(w, axis=axis))
                
def resultant_vector_length(alpha, w=None, d=None, axis=None,
                            axial_correction=1, ci=None, bootstrap_iter=None):
    """
    Computes mean resultant vector length for circular data.
    This statistic is sometimes also called vector strength.
    :param alpha: sample of angles in radians
    :param w: number of incidences in case of binned angle data
    :param ci: ci-confidence limits are computed via bootstrapping,
               default None.
    :param d: spacing of bin centers for binned data, if supplied
              correction factor is used to correct for bias in
              estimation of r, in radians (!)
    :param axis: compute along this dimension, default is None
                 (across all dimensions)
    :param axial_correction: axial correction (2,3,4,...), default is 1
    :param bootstrap_iter: number of bootstrap iterations
                          (number of samples if None)
    :return: mean resultant length
    References: [Fisher1995]_, [Jammalamadaka2001]_, [Zar2009]_
    """
    if axis is None:
        axis = 0
        alpha = alpha.ravel()
        if w is not None:
            w = w.ravel()

    cmean = _complex_mean(alpha, w=w, axis=axis,
                          axial_correction=axial_correction)

    # obtain length
    r = np.abs(cmean)

    # for data with known spacing, apply correction factor to correct for bias
    # in the estimation of r (see Zar, p. 601, equ. 26.16)
    if d is not None:
        if axial_correction > 1:
            print("Axial correction ignored for bias correction.")
        r *= d / 2 / np.sin(d / 2)
    return r
   
def rayleigh(alpha, w=None, d=None, axis=None):
    """
    Computes Rayleigh test for non-uniformity of circular data.
    H0: the population is uniformly distributed around the circle
    HA: the population is not distributed uniformly around the circle
    Assumption: the distribution has maximally one mode and the data is
    sampled from a von Mises distribution!
    
    :param alpha: sample of angles in radian
    :param w:     number of incidences in case of binned angle data
    :param d:     spacing of bin centers for binned data, if supplied
                  correction factor is used to correct for bias in
                  estimation of r
    :param axis:  compute along this dimension, default is None
                  if axis=None, array is raveled
    :return pval: two-tailed p-value
    :return z:    value of the z-statistic
    References: [Fisher1995]_, [Jammalamadaka2001]_, [Zar2009]_
    """
    # if axis is None:
    # axis = 0
    #     alpha = alpha.ravel()

    if w is None:
        w = np.ones_like(alpha)

    assert w.shape == alpha.shape, "Dimensions of alpha and w must match"

    r = resultant_vector_length(alpha, w=w, d=d, axis=axis)
    n = np.sum(w, axis=axis)

    # compute Rayleigh's R (equ. 27.1)
    R = n * r

    # compute Rayleigh's z (equ. 27.2)
    z = R ** 2 / n

    # compute p value using approxation in Zar, p. 617
    pval = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - R ** 2)) - (1 + 2 * n))

    return pval, z

def rayleigh_shuffle(samples,Nshuffle=1000,test='Rayleigh'):
    
    """ performs a test of circular uniformity (Rayleigh or Kappa)
    and compares the statistics with a population of randomly distributed angles """
    
    if test=='Rayleigh':
        _,stat = circstats.rayleigh(np.vstack(samples))
    elif test=='Kappa':
        stat, _, _ = scistats.vonmises.fit(np.vstack(samples))
    elif test=='rbar':
        _,stat,_ = circstats.mean(np.vstack(samples))
        
    random_scores=[]
    for N in range(Nshuffle):
        random_samples = 2*np.pi*np.random.rand(len(samples)) - np.pi # uniformly distributed on [0,2*pi]
        if test=='Rayleigh':
            _,rs = circstats.rayleigh(random_samples)
        elif test=='Kappa':
            rs, _, _ = scistats.vonmises.fit(random_samples)
        elif test=='rbar':
            _,rs,_ = circstats.mean(random_samples)
           
        random_scores.append( rs )
    
    pval = fklab.statistics.core.monte_carlo_pvalue(random_scores, stat, tails='right')
    
    return pval, stat

def HRtest(x,Nshuffle=1000):
    """
    Hermans-Rasson test for non-uniformity of circular data.
    [P,T] = HRTEST(X[,N]) computes Hermans-Rasson's test for the
    sample of angles in X. If X is a matrix, the test is computed
    independently on each column of X. The p-value is computed by simulation.
    The optional argument N determines the number of simulated distributions
    used to evaluate the p-value.

   H0: the population is uniformly distributed around the circle.
   H1: the population is *not* uniformly distributed around the circle.
   
   No assumptions are made about the number of modes or symmetry of the
   distribution.

    Parameters
    ----------
     x - sample of angles (in radians),
     N - the number of simulations used to compute the p-value (default: 1000).

    Returns
    -------
     p - p-value of Hermans-Rasson's test,
     T - the value of Hermans-Rasson's test statistic.
     
     %   Notes:
     %     1. Hermans-Rasson actually describe a family of tests. The test
     %        implemented here corresponds to their test statistic with beta = 2.
     %        This reportedly provides a good compromise when the data are unimodal.
     %     2. The Hermans-Rasson test performs poorly with symmetric distributions.
     %        In symmetric cases you're better off transforming the data to be
     %        unimodal and employing Raleigh's test (see Lander et al. 2018).
     %     3. The data are assumed to be continuously distributed.
     %
     %   Refs:
     %     1. Hermans M, Rasson J. (1985). A new Sobolev test for uniformity on the
     %        circle. Biometrika. 72:698–702. doi: 10.1093/biomet/72.3.698.
     %     2. Landler L, Ruxton GD, Malkemper EP. (2018). Circular data in biology:
     %        advice for effectively implementing statistical procedures. Behavioral
     %        ecology and sociobiology. 72(8) 128. doi: 10.1007/s00265-018-2538-y.

     % 2019-02-03 - Shaun L. Cloherty <s.cloherty@ieee.org>

    """


    # calculate the Hermans-Rasson test statistic
    T = tstat(x)
    
    # calculate p-value by simulation
    n = x.shape[0]
    
    urnd = 2*np.pi*np.random.rand(n,Nshuffle) - np.pi
    uT = tstat(urnd)
    
    #p = sum(bsxfun(@lt,uT(:),T))./N
    
    pval = fklab.statistics.core.monte_carlo_pvalue(uT, T, tails='left')
    
    return pval, T

def tstat(x):
    
  # Hermans-Rasson test statistic, beta = 2
  n = x.shape[1]
  
  T = np.hstack( [np.nan] * n )
  for col in range(n):

    dx = np.hstack( [ abs(x[R,col] - x[:,col]) for R in range(x.shape[0]) ] )

    T[col] = sum(np.pi - abs(np.pi - dx) + 2.895*abs(np.sin(dx)))
    
  return T


def plot_ratemap( rate1, **kwargs):
    
    #Define maze for rate map
    edges = [ [[0,60],[60,60]], [[60,60],[60,0]], [[120,60],[60,60]], [[60,60],[60,120]] ]
    edges = [fklab.geometry.shapes.polyline(x) for x in edges]
    plusmaze = fklab.geometry.shapes.graph(edges, nodes=[[0,60],[60,0],[120,60],[60,120],[60,60]])
    #bin the track
    bins, nbins, binsize = plusmaze.bin(binsize=5, separate=True)
    # compute bin centers
    bincenters = (bins[:-1] + bins[1:])/2.
    #initialize the ratemap
    data_plusmaze = dict( bins = bins, nbins = nbins,binsize = binsize,bincenters = bincenters,track = plusmaze,label = 'plusmaze')
    #parameters for plotting
    resolution = 1
    width = 15
    L, D, (x, y) = plusmaze.path2map(resolution=resolution)
    
    data_plusmaze['rate1'] = rate1
    if 'rate2' in kwargs.keys():
        data_plusmaze['rate2'] = kwargs['rate2']
        valid1 = np.logical_and(D>0,D<=width/2)
        valid2 = np.logical_and(D<0,D>=-width/2) 
    else:
        valid1 = np.logical_and(-width / 2 <= D, D <= width / 2)

    
    M = np.full(L.shape, np.nan)
    M[valid1] = scipy.interpolate.interp1d(data_plusmaze['bincenters'], data_plusmaze['rate1'],
             kind='nearest',bounds_error=False, fill_value='extrapolate')(L[valid1])
    
    if 'rate2' in kwargs.keys():
        #plot the other rate map on the other side  
        M[valid2] = scipy.interpolate.interp1d(data_plusmaze['bincenters'], -data_plusmaze['rate2'],
                 kind='nearest',bounds_error=False, fill_value='extrapolate')(L[valid2])      
        
    # compute the extent of the map
    extent = np.array([x[0], x[-1], y[0], y[-1]]) + np.array([-1,1,-1,1])*0.5*resolution
        
    # finally, show the image
    plt.figure(dpi=400)
    cmap = kwargs['cmap'] if 'cmap' in kwargs.keys() else 'BrBG'
    
    if 'title' in kwargs.keys():
        plt.title(kwargs['title'])
    if 'vmax' in kwargs.keys():
        vmax = kwargs['vmax']
        vmin = -vmax if 'rate2' in kwargs.keys() else 0
        plt.imshow(M, extent=extent, origin='lower', cmap=cmap,vmin=vmin,vmax=vmax)
    else:
        vmin = np.min(rate1) if 'vmin' not in kwargs.keys() else kwargs['vmin']
        vmax = np.max(rate1) if 'vmax' not in kwargs.keys() else kwargs['vmax']
        
        plt.imshow(M, extent=extent, origin='lower', cmap=cmap,vmin=vmin,vmax=vmax)

    plt.colorbar()
    plt.show()
    

def hellinger_sliding(posteriors,posterior_times,candidates,window_size=None,cutoff_score=None,
                      save=False,save_folder=None):

    if window_size is None:
        window_size = 5 #size of the sliding window in bins - 5 bins of 0.02 ms  = 100 ms window
    if cutoff_score is None:
        cutoff_score = 0.70 #the maximum distance score to be considered for further analysis

    timebins = [] 
    newposterior = []
    for N in range(len(posteriors)):

        #use a sliding window to find peaks in best fits
        hellinger =  fklab.statistics.distances.hellinger_distance( posteriors[N], candidates[N], axis=1 )
        movingavg = pd.Series(hellinger).rolling(window_size,center=False).mean().values
        selected_segments = fklab.segments.Segment.fromlogical(movingavg[window_size-1:]<cutoff_score)
        selected_segments.stop += window_size      
        selected_segments = selected_segments.join(gap=0) #remove overlap
        
        for S in range(len(selected_segments)):

            timebins.append( posterior_times[N][selected_segments.start[S]:selected_segments.stop[S]] )
            newposterior.append( posteriors[N][selected_segments.start[S]:selected_segments.stop[S]] )
            
    if save==True:
        #save replay events  
        dictionary_data = {'posteriors': newposterior,
                           'time_segments': timebins }
        with open(save_folder+"replay_segments_PFC.pkl", "wb") as replay_segments:
            pickle.dump(dictionary_data, replay_segments)
            
        #with h5py.File(save_folder+'replay_segments_PFC.hdf5', 'w') as h5f: 
        #    h5f.create_dataset('posteriors', data=np.vstack(newposterior))
        #    h5f.create_dataset('time_segments', data=np.vstack(timebins))
            
    return newposterior,timebins


def simplestats(values,statstype='paired',popmean=0,usetest=None,returnstring=True):
    
    """ function to test the difference between 1, 2 or 3 values using scipy,
    returns a formatted string, APA style that can be copied into a text 
    
    inputs: values - list of N = number of variables you want to test
            var2 - 1D array of second variable to test (can be a list or numpy array)
            
            statstype: 'paired' (default) or 'independent'
            usetest: None (default), 'parametric' or 'nonparametric'
                    if None: do a test of normality to check whether the test should be parametric or non-parametric 
                    
            popmean: in the case of only 1 sample, population mean to test against (default=0) """
        
    allvalues = np.concatenate(values)
    if statstype=='paired':
        degrfr = str(int(len(values[0]) - 1))
    else:
        degrfr = str(int(len(allvalues) - len(values)))
        
        
    if str(usetest)=='None': #no test type has been provided by the user
        #test for normality to decide between a parametric or non-parametric test
        normality = scistats.shapiro(allvalues)
        usetest = 'parametric' if normality.pvalue>=0.05 else 'nonparametric'

    if len(values)==1:
        if  usetest=='parametric': #values are normally distributed
            t,pval = scistats.ttest_1samp( values[0], popmean=popmean)
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'one sample t-test: t('+degrfr+')='+str(round(t,2))+', '+pstring
        elif usetest=='nonparametric':
            wilcoxon_res = scistats.wilcoxon( values[0] )
            pval=wilcoxon_res.pvalue
            W=int(wilcoxon_res.statistic)
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Wilcoxon one sample test: W('+degrfr+')='+str(W)+', '+pstring
            
    if len(values)==2:
        if usetest=='parametric': #values are normally distributed
            # perform ttest
            if statstype == 'paired':
                t,pval = scistats.ttest_rel(values[0],values[1])
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'paired samples t-test: t('+degrfr+')='+str(round(t,2))+', '+pstring
            else:
                t,pval = scistats.ttest_ind(values[0],values[1])
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'independent samples t-test: t('+degrfr+')='+str(round(t,2))+', '+pstring
    
        elif usetest=='nonparametric': #use a non-parametric test
        
            if statstype == 'paired':
                wilcoxon_res = scistats.wilcoxon(values[0],values[1])
                pval=wilcoxon_res.pvalue
                W=int(wilcoxon_res.statistic)
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'Wilcoxon signed-rank test: W('+degrfr+')='+str(W)+', '+pstring
                
            else:
                mannwhit_res = scistats.mannwhitneyu(values[0],values[1])
                pval=mannwhit_res.pvalue
                u=mannwhit_res.statistic
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'Mann-Whitney U test: U('+degrfr+')='+str(int(u))+', '+pstring
                
    elif len(values)==3:
        
        if statstype=='paired':
            if usetest=='parametric': #values are normally distributed
                #perform ANOVA 
                """ !! should be repeated measures anova """
                print('test not correct, look for repeated measures anova')
                result = scistats.f_oneway( allvalues[:,0], allvalues[:,1], allvalues[:,2])
                pval=result.pvalue
                F=result.statistic
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'ANOVA: F('+degrfr+')='+str(round(F,2))+', '+pstring
            
            elif usetest=='nonparametric': #use a non-parametric test
            
                result = scistats.friedmanchisquare( allvalues[:,0], allvalues[:,1], allvalues[:,2])
                pval=result.pvalue
                F=result.statistic
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'Friedman Chi-square: X('+degrfr+')='+str(round(F,2))+', '+pstring
        else: #independent samples        
        
            if usetest=='parametric': #values are normally distributed
                #perform ANOVA
                result = scistats.f_oneway( values[0],values[1],values[2] )
                pval=result.pvalue
                F=result.statistic
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'ANOVA: F('+degrfr+')='+str(round(F,2))+', '+pstring
        
            elif usetest=='nonparametric': #use a non-parametric test
                #perform kruskall wallis
                result = scistats.kruskal( values[0],values[1],values[2] )
                pval=result.pvalue
                F=result.statistic
                pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
                tteststr = 'Kruskal-Wallis: H('+degrfr+')='+str(round(F,2))+', '+pstring


    Means = ['M='+'{0:.2f}'.format(np.mean(values[N])) for N in range(len(values)) ]
    SEMs = ['SEM='+'{0:.2f}'.format(np.std(values[N])/np.sqrt(len(values[N]))) for N in range(len(values)) ]
    
    if returnstring==False:
        Means = [np.mean(values[N]) for N in range(len(values)) ]
        SEMs =  [np.std(values[N])/np.sqrt(len(values[N])) for N in range(len(values)) ]
        tteststr = pval
        
    return Means,SEMs,tteststr 
        
def getstats(df,varsname,index,statstype='mean',threshold=[],returnstring=True,usetest=None,absvalues=False):
    """get the stats for doing a t-test between two variables, for printing in the text
    inputs: lists of indices for variable1 and variable 2, (variable 2 is optional, if not given, only the M and SEM are returned)
    returnstring (optional; whether to return the values as a string)
    
    inputs:
        df - the concatenated dataframe of all animals
        varsname - the variable of interest - one of the headers of df (e.g. 'spatialtuning')
        index - a list of indices to compare (e.g. [ACC SWR modulated, ACC SWR unmodulated])
        statstype - 'mean' or 'perc' whether to get the mean of the variable, or the percentage that passes a certain threshold
        threshold: [string, int, string] - e.g. ['<',0.05,'abs'] - find the absolute values of less than 0.05
        
        returnstring - whether to return the stats as a string for printing, or if False, return the raw values for plotting
    
        usetest: None (default), 'parametric' or 'nonparametric'
                if None: do a test of normality to check whether the test should be parametric or non-parametric 
        absvalues: False (default) set to true if you want to use the absolute values in the array     
    
    outputs:
        means - a list of means with the same length as index
        sems - a list of SEMs with the same length as index
        teststr - a string of the statistical test done + the result
    """

    ops = {'>': operator.gt,
           '<': operator.lt,
           '>=': operator.ge,
           '<=': operator.le}
    
    #create lists of the same length as index, to get the means,SEMs and values of each category
    Means = []
    SEMs = []
    values =[]

    animals = np.unique( df['animal'].values ) #the different animals
        
    for I in range(len(index)):
        
        tempindex= index[I]
        indexvalues = []
        if len(tempindex)>0:
            
            meandict=dict()
                
            for animal in animals:
                currentanimal = np.intersect1d(tempindex, np.flatnonzero( df['animal'].values==animal) )
                
                if len(currentanimal)==0:
                    #print('data '+animal+' not included')
                    continue
                
                allsessions = np.unique( df['session'].values[currentanimal] )
                animalvals=[]
                for SESSION in allsessions: #for each unique cluster depth, pick one example randomly
                    
                    currentsession = np.intersect1d( np.flatnonzero(df['session'].values == SESSION), currentanimal)

                    #from this session, take the mean or percentage
                    #get rid of nans in the selection
                    selection =  df[varsname][currentsession]
                    selection = np.hstack(selection)[np.flatnonzero(~np.isnan(np.hstack(selection)))]
                    if len(selection)>0:
                        if statstype=='perc':
                            selection = abs(selection) if 'abs' in threshold else selection
                            percentage = np.flatnonzero(ops[threshold[0]](selection,threshold[1]))
                            sessionval = len(percentage) / len(selection) * 100
                        elif statstype=='mean':
                            if absvalues==True:
                                sessionval = np.mean(abs(selection))
                            else:
                                sessionval = np.mean(selection)
                        
                        indexvalues.append( sessionval )
                        animalvals.append( sessionval )
                        
                if len(animalvals)>0:        
                    meandict[animal]=np.vstack(animalvals)
                
            #get the mean and SEM of this index
            M=np.mean(indexvalues)
            SEM=np.std(indexvalues)/np.sqrt(len(indexvalues))
            meandict['mean'] = M
                
            Means.append( 'M='+'{0:.2f}'.format(M)  if returnstring else meandict )
            SEMs.append( 'SEM='+'{0:.2f}'.format(SEM)  if returnstring else SEM )
            values.append( np.vstack(indexvalues) )
    
    allvalues = np.vstack(values)[:,0]
    degrfr = str(int(len(allvalues) - len(index)))
    
    if str(usetest)=='None': #no test type has been provided by the user
        #test for normality to decide between a parametric or non-parametric test
        normality = scistats.shapiro(allvalues)
        usetest = 'parametric' if normality.pvalue>=0.05 else 'nonparametric'
    
    if len(values)==1:
        tteststr='No test done'
        
    elif len(values)==2:
        
        if usetest == 'parametric': #values are normally distributed
            # perform ttest
            t,pval = scistats.ttest_ind(np.hstack(values[0]),np.hstack(values[1]))
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'independent samples t-test: t('+degrfr+')='+str(round(t,2))+', '+pstring
        elif usetest == 'nonparametric':    
            u,pval = scistats.mannwhitneyu(values[0],values[1])
            pval=pval[0]
            u=u[0]
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Mann-Whitney U test: U('+degrfr+')='+str(int(u))+', '+pstring
           
    elif len(values)==3:
        if usetest == 'parametric':
            #perform ANOVA
            result = scistats.f_oneway( np.hstack(values[0]),np.hstack(values[1]),np.hstack(values[2]) )
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'ANOVA: F('+degrfr+')='+str(round(F,2))+', '+pstring
        
        elif usetest == 'nonparametric':
            #perform kruskal-Wallis
            result = scistats.kruskal( np.hstack(values[0]),np.hstack(values[1]),np.hstack(values[2]) )
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Kruskal-Wallis: H('+degrfr+')='+str(round(F,2))+', '+pstring

    elif len(values)==4:
        if usetest == 'parametric':
            #perform ANOVA
            result = scistats.f_oneway( np.hstack(values[0]),np.hstack(values[1]),np.hstack(values[2]),np.hstack(values[3]) )
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'ANOVA: F('+degrfr+')='+str(round(F,2))+', '+pstring
        
        elif usetest == 'nonparametric':
            #perform kruskal-Wallis
            result = scistats.kruskal( np.hstack(values[0]),np.hstack(values[1]),np.hstack(values[2]),np.hstack(values[3]) )
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Kruskal-Wallis: H('+degrfr+')='+str(round(F,2))+', '+pstring
            
    return Means,SEMs,tteststr    

def getstats_paired(df,varsnames,index,statstype='mean',threshold=[],returnstring=True,usetest=None,absvalues=False):
    """get the stats for doing a t-test between two variables, for printing in the text
    inputs: lists of indices for variable1 and variable 2, (variable 2 is optional, if not given, only the M and SEM are returned)
    returnstring (optional; whether to return the values as a string)
    
    inputs:
        df - the concatenated dataframe of all animals
        varsname - a list of variables to compare between - the headers of df (e.g. ['awake_ripplemodulation','ITI_ripplemodulation'])
        index - one index of clusters (e.g. ACC SWR modulated )
        statstype - 'mean' or 'perc' whether to get the mean of the variable, or the percentage that passes a certain threshold
        threshold: [string, int, string] - e.g. ['<',0.05,'abs'] - find the absolute values of less than 0.05
        
        returnstring - whether to return the stats as a string for printing, or if False, return the raw values for plotting
    
        usetest: None (default), 'parametric' or 'nonparametric'
                if None: do a test of normality to check whether the test should be parametric or non-parametric 
        absvalues: False (default) set to true if you want to use the absolute values in the array     
           
    outputs:
        means - a list of means with the same length as index
        sems - a list of SEMs with the same length as index
        teststr - a string of the statistical test done + the result
    """


    ops = {'>': operator.gt,
           '<': operator.lt,
           '>=': operator.ge,
           '<=': operator.le}
    
    #create lists of the same length as index, to get the means,SEMs and values of each category
    Means = []
    SEMs = []
    values =[]

    animals = np.unique( df['animal'].values ) #the different animals
        
    for I in range(len(varsnames)):
        
        varsname= varsnames[I]
        indexvalues = []
        if len(index)>0:
            
            meandict=dict()
                
            for animal in animals:
                currentanimal = np.intersect1d(index, np.flatnonzero( df['animal'].values==animal) )
                
                if len(currentanimal)==0:
                    #print('data '+animal+' not included')
                    continue
                
                allsessions = np.unique( df['session'].values[currentanimal] )
                animalvals=[]
                for SESSION in allsessions:
                    
                    currentsession = np.intersect1d( np.flatnonzero(df['session'].values == SESSION), currentanimal)

                    #from this session, take the mean or percentage
                    #get rid of nans in the selection
                    selection =  df[varsname][currentsession]
                    selection = np.hstack(selection)[np.flatnonzero(~np.isnan(np.hstack(selection)))]
                    if len(selection)==0:
                        indexvalues.append( np.nan )
                    else:
                        if statstype=='perc':
                            selection = abs(selection) if 'abs' in threshold else selection
                            percentage = np.flatnonzero(ops[threshold[0]](selection,threshold[1]))
                            sessionval = len(percentage) / len(selection) * 100
                        elif statstype=='mean':
                            
                            if absvalues==True:
                                sessionval = np.mean(abs(selection))
                            else:
                                sessionval = np.mean(selection)
                        
                        indexvalues.append( sessionval )
                        animalvals.append( sessionval )
                        
                if len(animalvals)>0:        
                    meandict[animal]=np.vstack(animalvals)
                
            #get the median and MAD of this index
            M=np.nanmean(indexvalues)
            SEM=np.nanstd(indexvalues)/np.sqrt(len(indexvalues))
            meandict['mean'] = M
                
            Means.append( 'M='+'{0:.2f}'.format(M)  if returnstring else meandict )
            SEMs.append( 'SEM='+'{0:.2f}'.format(SEM)  if returnstring else SEM )
            values.append( np.vstack(indexvalues) )
    
    #only keep values that are present in all conditions
    keepindex = []
    for V in range(len(values[0])):
        keepindex.append( all([ ~np.isnan(values[N][V]) for N in range(len(values)) ]) )
    keepindex = np.flatnonzero(keepindex)   
    degrfr = str(int(len(keepindex)-1))
    
    allvalues = np.hstack([ values[N][keepindex] for N in range(len(values)) ])

    if str(usetest)=='None': #no test type has been provided by the user
        #test for normality to decide between a parametric or non-parametric test
        normality = scistats.shapiro(allvalues)
        usetest = 'parametric' if normality.pvalue>=0.05 else 'nonparametric'
                
    if len(values)==1:
        tteststr='No test done'
        
    elif len(values)==2:

        if usetest == 'parametric':
            # perform ttest
            t,pval = scistats.ttest_rel(allvalues[:,0],allvalues[:,1])
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'paired samples t-test: t('+degrfr+')='+str(round(t,2))+', '+pstring
        elif usetest == 'nonparametric':
            wilcoxon_res = scistats.wilcoxon(allvalues[:,0],allvalues[:,1])
            pval=wilcoxon_res.pvalue
            W=int(wilcoxon_res.statistic)
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Wilcoxon signed-rank test: W('+degrfr+')='+str(W)+', '+pstring
           
    elif len(values)==3:

        if usetest == 'parametric':
            #perform ANOVA 
            """ !! should be repeated measures anova """
            print('test not correct, look for repeated measures anova')
            result = scistats.f_oneway( allvalues[:,0], allvalues[:,1], allvalues[:,2])
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'ANOVA: F('+degrfr+')='+str(round(F,2))+', '+pstring
        
        elif usetest == 'nonparametric':
        
            result = scistats.friedmanchisquare( allvalues[:,0], allvalues[:,1], allvalues[:,2])
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Friedman Chi-square: X('+degrfr+')='+str(round(F,2))+', '+pstring

    elif len(values)==4:

        if usetest == 'parametric':
            #perform ANOVA
            """ !! should be repeated measures anova """
            print('test not correct, look for repeated measures anova')
            result = scistats.f_oneway( allvalues[:,0], allvalues[:,1], allvalues[:,2], allvalues[:,3])
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'ANOVA: F('+degrfr+')='+str(round(F,2))+', '+pstring
        
        elif usetest == 'nonparametric':
        
            result = scistats.friedmanchisquare( allvalues[:,0], allvalues[:,1], allvalues[:,2], allvalues[:,3])
            pval=result.pvalue
            F=result.statistic
            pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
            tteststr = 'Friedman Chi-square: X('+degrfr+')='+str(round(F,2))+', '+pstring
            
    return Means,SEMs,tteststr   

def shuffle_headdirection(spikes1,spikes2,times1,times2):
    
    Nshuffle=250
    
    rates1 = np.sum(spikes1) / np.sum(times1) # total number of spikes divided by the total number of time spent in this category (e.g. predictive)
    rates2 = np.sum(spikes2) / np.sum(times2)
    
    headdir_index = (rates1-rates2) / (rates1+rates2) #head direction index is the difference between the rates, divided by the sum of both rates 
    
    rates1_pertrial = np.array(spikes1 / times1)[np.flatnonzero(~np.isnan(spikes1 / times1))] #remove NaNs (trials with no head direction in this category)
    rates2_pertrial = np.array(spikes2 / times2)[np.flatnonzero(~np.isnan(spikes2 / times2))]
    _,_,headdir_pval = simplestats([rates1_pertrial,rates2_pertrial],statstype='independent',returnstring=False) #perform a independent samples t-test per trial (cannot do paired because there is a different number of trials in the categories)
    
    #create a list of shuffled scores
    allspikes = np.hstack((spikes1,spikes2))
    alltimes = np.hstack((times1,times2))
    index=np.arange(len(allspikes))
    shuffled_scores=[[] for N in range(Nshuffle)]
    for N in range(Nshuffle):
        
        np.random.shuffle(index)
        index1=index[0:len(spikes1)]
        index2=index[len(spikes1):len(index)]
        sh_rates1 = np.sum(allspikes[index1]) / np.sum(alltimes[index1])
        sh_rates2 = np.sum(allspikes[index2]) / np.sum(alltimes[index2])

        shuffled_scores[N] = (sh_rates1-sh_rates2) / (sh_rates1+sh_rates2) 
        
    shuffled_index = shuffled_scores[0] #take the first of the shuffled scores as a shuffled head direction index (for population level analysis)
    shuffled_pval = fklab.statistics.core.monte_carlo_pvalue(shuffled_scores, headdir_index) #calculate the monte carlo pvalue of the shuffled population
        
    return headdir_index,headdir_pval,shuffled_index,shuffled_pval

def ripple_modulation(ripple_segments,spiketimescluster,timebin_params,usemean=False,Nshuffle = 250):

    timebin_segments = timebin_params['timebin_segments']
    #initialize the cluster modulation matrix
    clustermod = np.zeros((len(ripple_segments), len(timebin_segments) ))
    
    #loop through all ripples and find the spikes in the surrounding window
    for RIPPLE in range(len(ripple_segments)):
        spiketimesclusterripple = spiketimescluster-ripple_segments[RIPPLE].start
        findspikes = [ int(timebin_segments[BIN].contains(spiketimesclusterripple)[1]) for BIN in range(len(timebin_segments)) ]
        clustermod[RIPPLE, :] = np.hstack(findspikes)
            
    #there should be at least some spiking, only continue if there are more than 10 spikes around the ripple windows
    if np.sum(clustermod)<50:
        pval=np.nan
        zscore=np.nan
        zscorevector = np.hstack( [np.nan] * len(timebin_segments) )
        
    else:
        preSWR = timebin_params['preripple_window'] #use the first half of the window to do the zscoring (the time window before the start of the ripple)
        postSWR = timebin_params['postripple_window']
        zscorevector = (np.mean(clustermod, axis=0) - np.mean(clustermod[:,preSWR])) / np.std(clustermod[:,preSWR])
        if usemean==True:
            zscore =  np.nanmean( zscorevector[postSWR] )
        else:
            zscore =  zscorevector[ np.argmax(abs(zscorevector[postSWR])) + postSWR[0] ]
        
        shuffledscores = np.zeros(Nshuffle)
        for N in range(Nshuffle):

            random_data, _ = fklab.utilities.general.randomize( clustermod, axis=1, method='roll' )
            
            shuffledvector = (np.mean(random_data, axis=0) - np.mean(random_data[:,preSWR])) / np.std(random_data[:,preSWR])
            
            if usemean==True:
                shuffledscores[N] =  np.nanmean( shuffledvector[postSWR] )
            else:
                shuffledscores[N] =  shuffledvector[ np.argmax(abs(shuffledvector[postSWR])) + postSWR[0] ]            
            
        pval = ( np.sum(abs(shuffledscores)>=abs(zscore)) + 1. ) / (Nshuffle+1)
            
    return zscore,pval,zscorevector

def mixed_ripple_modulation(ripple_segments,spiketimescluster,timebin_params,usemean=False,Nshuffle = 250):

    timebin_segments = timebin_params['timebin_segments']
    #initialize the cluster modulation matrix
    clustermod = np.zeros((len(ripple_segments), len(timebin_segments) ))
    
    #loop through all ripples and find the spikes in the surrounding window
    for RIPPLE in range(len(ripple_segments)):
        spiketimesclusterripple = spiketimescluster-ripple_segments[RIPPLE].start
        findspikes = [ int(timebin_segments[BIN].contains(spiketimesclusterripple)[1]) for BIN in range(len(timebin_segments)) ]
        clustermod[RIPPLE, :] = np.hstack(findspikes)
            
    #there should be at least some spiking, only continue if there are more than 10 spikes around the ripple windows
    if np.sum(clustermod)<10:
        pval=np.nan
        
    else:
        preSWR = timebin_params['preripple_window'] #use the first half of the window to do the zscoring (the time window before the start of the ripple)
        postSWR = timebin_params['postripple_window']
        
        zscorematrix = (clustermod - np.mean(clustermod[:,preSWR])) / np.std(clustermod[:,preSWR])
        
        NSWR = len(ripple_segments)
        shuffledscores = np.zeros((Nshuffle,NSWR))
        
        for N in range(Nshuffle):

            random_data, _ = fklab.utilities.general.randomize( clustermod, axis=1, method='roll' )
            zscored = (random_data - np.mean(random_data[:,preSWR])) / np.std(random_data[:,preSWR])
            
            comparison =  np.max(abs(zscored)[:,postSWR],axis=1) > np.max(abs(zscorematrix)[:,postSWR],axis=1)    
            shuffledscores[N,:] =  comparison.astype(float)
            
        pval = ( np.sum(shuffledscores) + 1. ) / (NSWR * Nshuffle+1)
            
    return pval

def gkern(kernlen=21,output='forward',segpos=[],ripples_per_bin=[],mazeareas=[],speed=[]):
    
    """Function to return a kernel for the specific purpose of summing the
    start arm probabilities in order to predict the direction the animal will turn
    
    inputs:
        kernlen     - (int) kernel length
        output      - pick one of these options:
                    'forward'           - favors reactivations while the animal is close to the center
                    'flipped'           - favors reactivations while the animal is close to the start platform
                    'full'              - treats all reactivations equally
                    'distance'          - favors reactivations of the end platforms
                    'distance_flipped'  - favors reactivations of the center
       segpos: segmented_posterior (optional) - the posterior probabilities of the two end arms
       (only necessary for the options 'distance' and distance flipped)
       
    output:
        kernel - (list) in the case of 'distance' or 'distance_flipped'
        it is a list of length two for each of the end arms, otherwise its one
    """
    
    nsig=3

    x = np.linspace(-nsig, nsig, kernlen*2+1)
    kern1d = np.diff(scistats.norm.cdf(x))
    kernel = kern1d[0:kernlen]
    if len(kernel)==0:
        kernel=[]
    else:
        kernel = kernel * (1 / np.max(kernel)) #normalize so that the maximum is 1
        
        if output == 'flipped':
            kernel = np.flip(kernel)
        elif output == 'full':
            kernel[:] = 1
            
        elif output=='SWR' or output=='nonSWR':
            kernel = np.hstack(ripples_per_bin)
        if output=='nonSWR':
            kernel = 1-kernel
        
        if output=='start' or output=='arm' or output=='center' or output=='lowspeed':
            kernel = np.zeros(kernlen)
            
            if output=='start':
                kernel[np.flatnonzero(mazeareas=='Platform3')]=1
                kernel[np.flatnonzero(mazeareas=='Platform1')]=1
                
            elif output=='arm':
                kernel[np.flatnonzero(mazeareas=='Arm3')]=1
                kernel[np.flatnonzero(mazeareas=='Arm1')]=1
                
            elif output=='center':
                kernel[np.flatnonzero(mazeareas=='Center')]=1

            
        if output=='distance' or output=='distance_flipped': #in this case use a seperate kernel for both end arms
            #weight the probabilities according to the distance on the maze (end platform reactivations count for more than center reactivations)
            kernel = [ (np.argmax(segpos[ARM][0:kernlen],axis=1)+1) /  (segpos[ARM].shape[1]+1)  for ARM in range(len(segpos)) ]
            if output=='distance_flipped':
                kernel = [1-kern for kern in kernel ]  
                
        else:
            kernel=[kernel]*2
        
    return kernel

def gkernold(kernlen=21, nsig=3,output='2d'):
    
    """Function to return a gausian kernel
    
    inputs:
        kernel length (int)
        sigma (ind)
        ouput - str (optional) '2d' or '1d' or '1d half' """
    
    if 'half' in output:
        kernlen = kernlen*2
        
    x = np.linspace(-nsig, nsig, kernlen+1)
    kern1d = np.diff(scistats.norm.cdf(x))
    kern2d = np.outer(kern1d, kern1d)
    kern2d = kern2d/kern2d.sum()
    
    kernel = kern2d if output=='2d' else kern1d
    if 'half' in output:
        kernel = kernel[0:int(len(kernel)/2)]
        
    return kernel

def get_previous_rule(params,SESSION):
    
    Allrules = ['Allo-Arm2', 'Allo-Arm4', 'Cue-Lines','Cue-Dots']
    
    if SESSION==0: #for the very first session, the previous rule is the one that is not among the other rules
        previousrule = np.flatnonzero( [Allrules[R] not in np.unique(params['Allrules']) for R in range(len(Allrules)) ] )
        if len(previousrule)==1:
            previousrule = Allrules[int(previousrule)]
        else:
            #this is an initial learning session
            previousrule = 'nan'
    else: #for all other sessions, the previous rule is the rule from the day before (only used with reinstatement trials)          
        previousrule = params['Allrules'][SESSION-1]
        
    return previousrule

def segment_posterior(posterior,armnumbers,pos_seg,takennontaken=True):
    
    segmented_posterior = np.hstack( [np.nan] * posterior.shape[1] )

    if takennontaken==False: #if you don't want to differentiate taken and non-taken trajectories, take the highest start arm and highest end arm first
        endarms=[1,3]
        startarms=[0,2]
        
        #the highest probability start arm and end arm
        endarm = endarms[ np.argmax( [np.mean(posterior[:,pos_seg[1][-1]]), np.mean(posterior[:,pos_seg[3][-1]])] ) ]
        startarm = startarms[ np.argmax( [np.mean(posterior[:,pos_seg[0][0]]), np.mean(posterior[:,pos_seg[2][0]])] ) ]
        index = np.hstack((pos_seg[startarm],pos_seg[endarm] ))
        highposterior = np.mean( posterior[:,np.hstack(index)],axis=0 )
        #the lowest probability start arm and end arm
        endarm = endarms[ np.argmin( [np.mean(posterior[:,pos_seg[1][-1]]), np.mean(posterior[:,pos_seg[3][-1]])] ) ]
        startarm = startarms[ np.argmin( [np.mean(posterior[:,pos_seg[0][0]]), np.mean(posterior[:,pos_seg[2][0]])] ) ]
        index = np.hstack((pos_seg[startarm],pos_seg[endarm] ))
        lowposterior = np.mean( posterior[:,np.hstack(index)],axis=0 )                        
        
        segmented_posterior = np.hstack(( highposterior, lowposterior ))
    
    else:
        possiblearms=[[0,2],[1,3]] #startarm 1 and 3, end arm 2 and 4
        if armnumbers[0] in possiblearms[0] and armnumbers[1] in possiblearms[1]: #exclude trials where the animal went straight or back
            
            otherarmnumbers = [ possiblearms[0][int(np.flatnonzero(armnumbers[0]!=np.hstack(possiblearms[0])))],
                                possiblearms[1][int(np.flatnonzero(armnumbers[1]!=np.hstack(possiblearms[1])))] ]
    
            indexcurrent = np.hstack(( pos_seg[armnumbers[0]],pos_seg[armnumbers[1]] ))
            indexother = np.hstack(( pos_seg[otherarmnumbers[0]],pos_seg[otherarmnumbers[1]] ))
            
            segmented_posterior = np.mean(posterior,axis=0)[np.hstack(( indexcurrent, indexother))]
            
    return segmented_posterior

def predicted_direction(posteriors,endarmindex,endarm,kernel,goalarms,posterior_segmentation,normalizeto='goalarms'):
    
    """ normalize to: 'goalarms' or 'all'
    normalize to the total sum of non-local goal arm representations,
    or normalize to the tot sum of all representations - much lower absolute numbers but maybe more fair
    in case of very low 
    """
    
    summed_posterior = [ np.sum(posteriors[:,posterior_segmentation[ARM]],axis=1) for ARM in goalarms ]
    decodedendarm = [ np.sum( summed_posterior[ARM][0:endarmindex]*kernel[ARM] ) for ARM in goalarms ]
    
    #take the difference between prediced and non-predicted as the measure (perfect prediction =1, perfect prediction of the other arm = -1)
    notendarm = goalarms[ int(np.flatnonzero(np.hstack(goalarms)!=endarm)) ]
    norm =  np.sum(decodedendarm) if normalizeto=='goalarms' else np.sum(kernel[0])
    
    predicted = (decodedendarm[endarm]-decodedendarm[notendarm]) / norm
    
    return predicted

def isi_violations(spike_train, duration, isi_threshold=0.0015, min_isi=0):
    
    """Calculate Inter-Spike Interval (ISI) violations for a spike train.
    Based on metric described in Hill et al. (2011) J Neurosci 31: 8699-8705
    Originally written in Matlab by Nick Steinmetz (https://github.com/cortex-lab/sortingQuality)
    Converted to Python by Daniel Denman
    Inputs:
    -------
    spike_train : array of monotonically increasing spike times (in seconds) [t1, t2, t3, ...]
    duration : length of recording (seconds)
    isi_threshold : threshold for classifying adjacent spikes as an ISI violation
      - this is the biophysical refractory period
    min_isi : minimum possible inter-spike interval (default = 0)
      - this is the artificial refractory period enforced by the data acquisition system
        or post-processing algorithms
    Outputs:
    --------
    fpRate : rate of contaminating spikes as a fraction of overall rate
      - higher values indicate more contamination
    num_violations : total number of violations detected
    """
    isis_initial = np.diff(spike_train)

    if min_isi > 0:
        duplicate_spikes = np.where(isis_initial <= min_isi)[0]
        spike_train = np.delete(spike_train, duplicate_spikes + 1)

    isis = np.diff(spike_train)
    num_spikes = len(spike_train)
    num_violations = sum(isis < isi_threshold)
    violation_time = 2 * num_spikes * (isi_threshold - min_isi)
    total_rate = spike_train.size / duration
    violation_rate = num_violations / violation_time
    fpRate = violation_rate / total_rate

    return fpRate

# def spatial_information(spike_rate, occupancy, units="bits/spike"):
#     """Compute spatial information measure.

#     Parameters
#     ----------
#     spike_rate : array or sequence of arrays
#     occupancy : array
#     units : {'bits/spike','bits/second'}

#     Returns
#     -------
#     scalar or list of scalars

#     """
#     spike_rate = np.array(spike_rate, copy=False)
#     occupancy = np.array(occupancy, copy=False)

#     nspikes = spike_rate * occupancy
#     totalspikes = np.nansum(nspikes)
#     totaltime = np.nansum(occupancy)
#     totalrate = totalspikes / totaltime #total spike rate on the maze
    
#     norm_spikes = nspikes / totalspikes #normalized spike count
#     norm_rate = spike_rate / totalrate #normalized spike rate
    
#     si = np.nansum( norm_spikes * np.log2( norm_rate ) )

#     if units == "bits/second":
#         si = [x * y / totaltime for x, y in zip(si, totalspikes)]

#     return si

def get_spatial_information(spatialindex,timespent,concat_time,spiketimesclustertrial,trials,Nshuffle=250):

    #normalize the spike rates and time segments to the start of the trials (as if all the trials were concatenated and the first one started at 0)
    cumdur = np.hstack(( 0, np.cumsum(trials.duration) ))
    normalized_st = np.hstack( [ spiketimesclustertrial[ trials[TRIAL].contains(spiketimesclustertrial)[0] ] - trials.start[TRIAL] + cumdur[TRIAL] for TRIAL in range(len(trials)) ] )
    
    #create a vector of shuffled scores
    shuffledscores=[[] for N in range(Nshuffle) ]
    for N in range(Nshuffle):
        
        add_time = np.random.randint(10,30) #add 10-30 s for each spike (Sauer et al., 2022)
        randomized_spiketimes = normalized_st + add_time 
        findedges =  np.flatnonzero(randomized_spiketimes>cumdur[-1]) #wrap the edges around
        randomized_spiketimes[findedges] = abs( cumdur[-1] - randomized_spiketimes[findedges] )
                    
        spike_per_pos = np.zeros(len(concat_time))                            
        for pos in range(len(concat_time)):
            if len(concat_time[pos])>0:
                temptime = fklab.segments.Segment( np.vstack( concat_time[pos] ) ) #the segments of time spent with this head direction
                for SEGMENT in range(len(temptime)):
                    nspikes = int( temptime[SEGMENT].contains(spiketimesclustertrial)[1] )
                    spike_per_pos[pos]+=nspikes
        
        shuffled_spikerate = np.divide(spike_per_pos,timespent) #divide by the time spent to get the rate in Hz
        shuffledscores[N] = fklabinfo.spatial_information(shuffled_spikerate,timespent)[0]

    pval = ( np.sum(shuffledscores>=spatialindex) + 1. ) / (Nshuffle+1)
    
    return pval

def point_pos(x0, y0, d, rad):
    """ get the distance to x and y
    given the starting point x0 and y0, the distance d and the radians rad """
    x1 = x0 + d*cos(rad)
    y1 = y0 + d*sin(rad)
    
    dx = x1-x0
    dy = y1-y0
    return dx,dy 

# helper function to perform circular shift of spike trains within selected time windows
def shift_spike_trains_helper(spike_t, segments, nshuffle):
    
    duration = np.sum(segments.duration)
    
    for k in range(nshuffle):
        shift = np.random.uniform(0, duration)
        modified_spike_t = [
            shift_events(
                t, shift=shift, segments=segments, circular=True
            )
            for t in spike_t
        ]
        yield modified_spike_t
            
def spatial_information(maze,xypos,behavior_time,spiketimescluster,windows,grid_resolution=5,
                        exclude_regions=[], bandwidth=1,nshuffle=250,stimulus_duration=1./25):
    
    """ inputs:

    maze: maze object
    xypos: (n,2) array with (x,y) locations
    behavior_time /pos_t: (n,) array with behavioral times
    spiketimescluster /spike_t: list of spike trains
    windows: (m,2) array of selected time windows
    
    optional:
    exclude_regions = [] list of shapes that should be excluded from rate map (e.g., reward platforms)
    bandwidth = 2.5 -  float, size of gaussian kernel
    nshuffle = 250 - int, number of shuffles
    stimulus_duration = 1./25 - float, duration of single position sample
    
    """

    # compute linearized position
    linear_position = maze.point2path(xypos)[0]

    # define function to select valid positions
    if not exclude_regions is None and len(exclude_regions)>0:
        select_position = lambda x: np.logical_and.reduce(
            [~roi.contains(maze.path2point(x)) for roi in exclude_regions]
        )
    else:
        select_position = None
        
    # prepare maze data
    maze_data = fklab.decode_tools.prepare_maze_for_encoding(
        maze,
        dx=grid_resolution, # spacing for sampling grid
        select_position = select_position
    )
    
    # construct Encoded space to represent location on maze
    space = fklab.ratemap.kde.kde.EncodedSpace(
        "x", maze_data[0]['discrete_positions'], maze_data[0]['distances']**2, bandwidth=bandwidth
    )
    
    # construct sampling grid
    grid = space.grid(maze_data[0]['sample_grid'], maze_data[0]['valid'])

    result = {}
    si = {}

    # generator of shuffled spike times
    shuffled_events = shift_spike_trains_helper(spiketimescluster, windows, nshuffle)

    stimdata = linear_position[windows.contains(behavior_time)[0]]

    # result is a dictionary with the outputs of `ratemap` as key/value pairs
    result = {
        key: np.stack(z) for key, z in zip(
            ('event_rate', 'eventcount_density', 'occupancy_density'),
            zip(*[
                fklab.ratemap.kde.ratemap(
                    *[
                        fklab.ratemap.compute_variable_at_times(
                            t, linear_position, var_t=behavior_time, segments=windows
                        ) for t in modified_spike_t
                    ],
                    stimdata=stimdata,
                    kernel=space,
                    samplegrid=grid,
                    stimduration=stimulus_duration
                )
                # go through real data and shuffles versions
                for modified_spike_t in itertools.chain((spiketimescluster,), shuffled_events)
            ])
        )
    }

    # compute spatial information
    si = {
        u: np.stack(
            [
                fklab.statistics.information.spatial_information(
                    list(result['event_rate'][k]),
                    result['occupancy_density'][k],
                    units=u
                )
                for k in range(nshuffle+1)
            ]
        )
        for u in ('bits/spike', 'bits/second')
    }

    # split real data and shuffles
    if nshuffle>0:
        shuffle_result = {v:y[1:] for v, y in result.items()}
        shuffle_si = {v:y[1:] for v, y in si.items()}
    else:
        shuffle_result, shuffle_si = None, None

    result = {v:y[0] for v, y in result.items()}
    si = {v:y[0] for v, y in si.items()}

    # compute statistics
    if nshuffle>0:
        stats = {
            u:{
                'p-value': fklab.statistics.core.monte_carlo_pvalue(shuffle_si[u], si[u]),
                'z-score': (si[u]-np.mean(shuffle_si[u], axis=0))/np.std(shuffle_si[u], axis=0),
            }
            for u in ('bits/spike', 'bits/second')
        }
    else:
        stats = None

    # sampling grid
    posgrid = np.squeeze(grid.points())
    
    return si, result, shuffle_result, stats, posgrid


def shift_events(events, shift=0, segments=None, circular=True):
    """Circularly shift event times by a fixed value.

    Parameters
    ----------
    events : 1d-array
        Array of (sorted) event times.
    shift : float
        By how much to shift the event times.
    segments : (n,2) array or Segment
        Time windows in which to perform the shift. The time windows are considered
        as a single contiguous time window for the purpose of the shift. Events
        outside the time windows are not shifted.
    circular : bool
        If True, events at the boundaries will shift to the opposite boundary. If False,
        events that are shifted outside the first/last time winodw will be removed.

    Returns
    -------
    events : 1d array
        Time-shifted events

    """
    if len(events) <= 1:
        if circular:
            return events
        else:
            return events + shift

    # more than 1 event
    if segments is None:
        # add small number to segment end, so that last event is inside the segment
        segments = fklab.segments.Segment(
            [[events[0], events[-1] + np.finfo(float).eps]]
        )
    else:
        segments = fklab.segments.Segment(segments)

    # 1. remove segment overlap
    segments = segments.removeoverlap(strict=False)
    durations = segments.duration
    duration = np.sum(durations)

    # 2. for all spikes, find corresponding segments
    isinseg, _, idx = segments.contains(events, expand=True)
    seg_idx = np.full(len(events), -1, dtype=int)
    for k, a in enumerate(idx):
        seg_idx[a] = k

    # 3. find cumulative inter-segment-intervals
    isi = np.cumsum(np.concatenate([[0], segments.start[1:] - segments.stop[:-1]]))

    # 4. adjust event times
    adjusted_events = events[isinseg] - isi[seg_idx[isinseg]]

    # 5. circularly shift spike trains
    adjusted_events += shift
    if circular:
        adjusted_events[adjusted_events >= segments.start[0] + duration] -= duration
        adjusted_events[adjusted_events < segments.start[0]] += duration

    # 6. for all adjusted spikes, find corresponding segment
    adjusted_segs = segments - isi[:, None]
    keep, _, idx = fklab.segments.segment_contains(
        adjusted_segs, adjusted_events, issorted=False, expand=True
    )
    seg_idx = np.full(len(adjusted_events), -1, dtype=int)
    for k, a in enumerate(idx):
        seg_idx[a] = k

    # 7. adjust event times
    isinseg = np.flatnonzero(isinseg)
    shifted_events = events.copy()
    shifted_events[isinseg[keep]] = adjusted_events[keep] + isi[seg_idx][keep]

    if not circular:
        shifted_events = np.delete(shifted_events, isinseg[~keep])

    return np.sort(shifted_events)