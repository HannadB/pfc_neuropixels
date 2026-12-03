"""
============================================
Theta modulation (:mod:`fklab.spikes.theta`)
============================================

.. currentmodule:: fklab.spikes.theta

Functions to analyze theta modulation of spiking activity.

"""
# import collections
import pathlib
from dataclasses import dataclass

import h5py
import numpy as np
import scipy.integrate
import scipy.interpolate

import fklab.events
import fklab.segments
import fklab.signals.core
import fklab.signals.multitaper as mt
import fklab.statistics.core

__all__ = [
    "FrozenThetaPowerModulationResult",
    "relative_power",
    "peak_power_index",
    "theta_power_modulation",
    "theta_power_modulation_stats",
]


@dataclass(frozen=True)
class FrozenThetaPowerModulationResult:
    psd: list[float] = None
    frequency: list[float] = None
    power: tuple[float] = None
    total_power: float = None
    relative_power: tuple[float] = None
    peak_index: tuple[float] = None
    parameters: dict = None

    def to_hdf5(self, file, path="/", mode="x"):

        close_file = False
        if isinstance(file, (str, pathlib.Path)):
            # open file
            file = h5py.File(file, mode)
            h = file[path]
            close_file = True
        else:
            h = file

        try:
            h["psd"] = self.psd
            h["frequency"] = self.frequency
            h["power"] = self.power
            h["total_power"] = self.total_power
            h["relative_power"] = self.relative_power
            h["peak_index"] = self.peak_index
            for key, value in self.parameters.items():
                h.attrs[key] = value
        except:
            raise
        finally:
            if close_file:
                file.close()

    @classmethod
    def from_hdf5(cls, file, path="/"):

        # open file
        close_file = False
        if isinstance(file, (str, pathlib.Path)):
            file = h5py.File(file, "r")
            h = file[path]
            close_file = True
        else:
            h = file

        try:
            psd = h["psd"][()]
            freq = h["frequency"][()]
            power = h["power"][()]
            total_power = h["total_power"][()]
            relative_power = h["relative_power"][()]
            peak_index = h["peak_index"][()]
            parameters = dict(h.attrs)
        except:
            raise
        finally:
            if close_file:
                file.close()

        return cls(psd, freq, power, total_power, relative_power, peak_index, parameters)


def relative_power(f, psd, freq_bands=((6, 10),), reference_band=(1, 50)):
    """Compute relative power in spectrum for target frequency bands.

    Parameters
    ----------
    f : 1d array
        Frequency vector.
    psd : 1d array
        Power spectrum.
    freq_bands : iterator
        Sequence of (low,high) frequency bands.
    reference_band : (low,high)
        Reference frequency band.

    Returns
    -------
    power : 1d array
        Spectral power in target frequency bands.
    total_power : float
        Spectral power in reference frequency band.
    rel_power : 1d array
        Power in target frequency bands relative to reference band.


    """

    idx_total = np.logical_and(f >= reference_band[0], f <= reference_band[1])
    # compute the absolute power in specified power bands
    total_power = scipy.integrate.simpson(psd[idx_total], x=f[idx_total])

    power = np.zeros(len(freq_bands))

    for k, band in enumerate(freq_bands):
        idx = np.logical_and(f >= band[0], f <= band[1])
        # compute the absolute power for band
        power[k] = scipy.integrate.simpson(psd[idx], x=f[idx])

    # compute relative power
    rel_power = power / total_power

    return power, total_power, rel_power


def peak_power_index(f, psd, window=(6, 10), width=1.5):
    """

    Parameters
    ----------
    f : 1d array
        Frequency vector.
    psd : 1d array
        Power spectrum.
    window : (low, high)
        Frequency band within which to look for power peak.
    width : float
        Base of the power peak is defined as (-width, width) frequency band
        around the peak frequency.

    Returns
    -------
    peak_index : float
        Peak power index, computed as (peak power - base power)/(peak power + base power).
    peak_power : float
    base_power : float
    peak_frequency : float
    peak : float
        Power density at the peak frequency.
    base_frequency : (2,) array
    base : (2,) array
        Power density at base frequencies.

    """

    idx = np.logical_and(f >= window[0], f <= window[1])

    interpolator = scipy.interpolate.interp1d(f, psd, kind="linear")

    # find local peak in bands
    fpeak, peak = fklab.signals.core.localextrema(
        psd[idx], x=f[idx], method="gradient", kind="maxima"
    )
    if len(fpeak) > 0:
        # maximum local peak
        pidx = np.argmax(peak)
        peak = peak[pidx]
        fpeak = fpeak[pidx]
    else:
        fpeak = np.mean(window)
        peak = interpolator(fpeak)

    # find values on either side of peak (at +- width Hz)
    fbase = fpeak + np.array([-width, width])
    base = interpolator(fbase)

    # compute integrated power in band with and without peak
    idx = np.logical_and(f > fbase[0], f < fbase[1])
    ppeak = scipy.integrate.simpson(
        np.pad(psd[idx], 1, constant_values=(base,)),
        np.pad(f[idx], 1, constant_values=(fbase,)),
    )
    pbase = np.mean(base) * np.diff(fbase)

    # compute index
    peak_index = (ppeak - pbase) / (ppeak + pbase)

    return (
        float(peak_index),
        float(ppeak),
        float(pbase),
        float(fpeak),
        float(peak),
        fbase,
        base,
    )


def theta_power_modulation(
    spike_t,
    segments,
    bin_size=0.001,
    window_size=2,
    bandwidth=1,
    freq_bands=((6, 10),),
    peak_widths=(1.5,),
    reference_band=(1, 50),
):
    """Quantify theta modulation in the power spectrum of spike train.

    Parameters
    ----------
    spike_t : 1d array
        Spike times.
    segments : (n,2) array like
        Time windows for which theta modulation is computed.
    bin_size : float
        Size in seconds of time bins for binning spike train.
    window_size, bandwidth : float
        Parameters for computing multi-taper spectrum
    freq_bands : (n,2) array-like
        Frequency bands for which to compute modulation.
    peak_widths : (n,) array-like
        Widths for computing peak index for each frequency band.
    reference_band : (2,) array-like
        Reference frequency band.


    Returns
    -------
    FrozenThetaPowerModulationResult

    """

    nspikes = np.sum(segments.contains(spike_t)[0])
    duration = np.sum(segments.duration)

    # check_spikes(spike_t, segments)
    if nspikes == 0:
        # construct empty result
        opt = mt.mtoptions(bandwidth=bandwidth, fpass=reference_band)
        f, fselect = opt.frequencies(np.round(window_size / bin_size), fs=1.0 / bin_size)
        f = f[fselect]
        return FrozenThetaPowerModulationResult(
            psd=np.full(len(f), np.NaN),
            frequency=f,
            power=np.full(len(freq_bands), np.NaN),
            total_power=np.NaN,
            relative_power=np.full(len(freq_bands), np.NaN),
            peak_index=np.full(len(freq_bands), np.NaN),
            parameters={
                "freq_bands": freq_bands,
                "reference_band": reference_band,
                "bin_size": bin_size,
                "window_size": window_size,
                "bandwidth": bandwidth,
                "segments": segments,
                "peak_widths": peak_widths,
            },
        )

    # determine start and end times
    start, end = spike_t[0] - 0.5 * bin_size, spike_t[-1] + 0.5 * bin_size

    # bin spike times
    bins = fklab.segments.check_segments(np.arange(start, end, bin_size))
    spikes_binned = fklab.events.basic_algorithms.fastbin(spike_t, bins) / bin_size
    spikes_binned -= nspikes / duration  # subtract mean rate in segments

    # compute spectrum
    psd, f, _, _ = mt.mtspectrum(
        spikes_binned.ravel(),
        fs=1.0 / bin_size,
        window_size=window_size,
        bandwidth=bandwidth,
        start_time=spike_t[0],
        fpass=reference_band,
        epochs=segments,
    )

    # method 1: realtive power in frequency band compared to reference band
    power, total_power, rel_power = relative_power(f, psd, freq_bands, reference_band)

    # method 2: peak vs base power in target frequency band
    peak_index = np.array(
        [peak_power_index(f, psd, band, w)[0] for band, w in zip(freq_bands, peak_widths)]
    )

    return FrozenThetaPowerModulationResult(
        psd,
        f,
        power,
        total_power,
        rel_power,
        peak_index,
        parameters={
            "freq_bands": freq_bands,
            "reference_band": reference_band,
            "bin_size": bin_size,
            "window_size": window_size,
            "bandwidth": bandwidth,
            "segments": segments,
            "peak_widths": peak_widths,
        },
    )


def theta_power_modulation_stats(spike_t, segments, randomizer=None, n=500, **kwargs):
    """Compute theta modulation statistics based on shuffled spike trains.

    Parameters
    ----------
    spike_t : 1d array
        Spike times.
    segments : (n,2) array like
        Time windows for which theta modulation is computed.
    randomizer : function
        Function that takes a spike train and returns a randomized
        spike train.
    n : int
        Number of shuffles.
    **kwargs :
        Extra arguments for `theta_power_modulation` function.

    Returns
    -------
    result : FrozenThetaPowerModulationResult
    pval : dict
    zscore : dict
    shuffle_result : dict

    """

    result = theta_power_modulation(spike_t, segments, **kwargs)

    if n > 0 and randomizer is not None:
        shuffle_result = [
            theta_power_modulation(randomizer(spike_t), segments, **kwargs)
            for _ in range(n)
        ]

        shuffle_result = {
            "psd": np.row_stack([k.psd for k in shuffle_result]),
            "frequency": shuffle_result[0].frequency,
            "power": np.row_stack([k.power for k in shuffle_result]),
            "total_power": np.row_stack([k.total_power for k in shuffle_result]),
            "relative_power": np.row_stack([k.relative_power for k in shuffle_result]),
            "peak_index": np.row_stack([k.peak_index for k in shuffle_result]),
        }

        pval = {
            key: fklab.statistics.core.monte_carlo_pvalue(
                shuffle_result[key], getattr(result, key), axis=0
            )
            for key in ("relative_power", "peak_index")
        }

        zscore = {
            key: (
                (getattr(result, key) - np.mean(shuffle_result[key], axis=0))
                / np.std(shuffle_result[key], axis=0)
            )
            for key in ("relative_power", "peak_index")
        }

    else:
        shuffle_result = None
        pval = None
        zscore = None

    return result, pval, zscore, shuffle_result
