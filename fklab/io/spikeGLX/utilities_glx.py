"""
============================================================
SpikeGLX data class (:mod:`fklab.io.spikeGLX.utilities_glx`)
============================================================

.. currentmodule:: fklab.io.spikeGLX.utilities_glx
"""
from pathlib import Path
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union
from typing import overload

import numpy as np

from fklab.io.spikeGLX.channel_map import ChannelMap
from fklab.io.spikeGLX.imec_imro import ShankMap, load_imro
from . import readSGLX as glx

__all__ = ["Glx"]


class Glx:
    def __init__(self, path: Union[str, Path]):
        """

        Parameters
        ----------
        path: str, Path
            path to the bin file from spikeGLX

        """
        if isinstance(path, str):
            path = Path(path)

        if path.name.endswith(".meta"):
            path = path.with_suffix(".bin")

        if not path.name.endswith(".bin"):
            raise ValueError(f"not a bin file : {path}")

        if not path.exists():
            raise FileNotFoundError(str(path))

        if not path.is_file():
            raise FileNotFoundError(f"not a file : {path}")

        # data

        self._glx_path = path
        self._glx_data = glx.load_raw_data(path)
        self._glx_meta = glx.readMeta(path.with_suffix(".meta"))

        # cache

        self._channel_map: Optional[ChannelMap] = None

    @property
    def data_path(self) -> Path:
        return self._glx_path

    @property
    def meta_path(self) -> Path:
        return self._glx_path.with_suffix(".meta")

    def meta(self):
        return self._glx_meta

    @property
    def total_channels(self) -> int:
        """Get total channel number."""
        return self._glx_data.shape[0]

    @property
    def total_time_steps(self) -> int:
        """Get total time steps"""
        return self._glx_data.shape[1]

    @property
    def shape(self) -> Tuple[int, int]:
        """data shape. (total_channels, total_time_steps)"""
        return self._glx_data.shape

    @property
    def sample_rate(self) -> int:
        """Get glx sampling rate."""
        return int(glx.SampRate(self._glx_meta))

    @property
    def time_duration(self) -> float:
        """Get total time duration."""
        return self.total_time_steps / self.sample_rate

    @overload
    def time_steps(self, t: Union[int, float]) -> int:
        pass

    @overload
    def time_steps(self, t: Union[Tuple[float, ...], List[float]]) -> List[int]:
        pass

    @overload
    def time_steps(self, t: np.ndarray) -> np.ndarray:
        pass

    def time_steps(self, t):
        """Transform the time from sec to step.

        Parameters
        ----------
        t : int, float, list of float, 1-D array
            time in second

        Returns
        -------
        time_step
            time step

        """
        s = self.sample_rate

        if isinstance(t, (int, float)) or np.isscalar(t):
            return int(t * s)
        elif isinstance(t, (list, tuple)):
            return list(map(lambda it: int(it * s), t))
        elif isinstance(t, np.ndarray):
            return (t * s).astype(np.int)
        else:
            raise TypeError

    def time_slice(self, time_range: Union[slice, Tuple[float, float]]) -> slice:
        """Transform the time from sec to step slice.

        Parameters
        ----------
        time_range : slice, tuple of float
            time range in second
        apply_time_offset : bool
            apply time offset, transform from Neuralynx domain to Neuropixel domain.

        Returns
        -------
        slice
            time step slice

        """
        if isinstance(time_range, slice):
            if time_range.step is not None:
                raise ValueError("time range with step")

            time_range = (time_range.start, time_range.stop)

        s = self.sample_rate
        return slice(
            int(time_range[0] * s) if time_range[0] is not None else None,
            int(time_range[1] * s) if time_range[1] is not None else None,
        )

    # wrap function from readSGLX

    @property
    def int2volts(self) -> float:
        """Compute the factor data/voltage.

        References
        ----------
        fklab.io.spikeGLX.readSGLX.Int2Volts

        """
        return glx.Int2Volts(self._glx_meta)

    @property
    def original_channels(self) -> np.ndarray:
        """Get original_channels.

        References
        ----------
        fklab.io.spikeGLX.readSGLX.OriginalChans

        """
        return glx.OriginalChans(self._glx_meta)

    @property
    def channel_gains(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get gain for each channels.

        References
        ----------
        fklab.io.spikeGLX.readSGLX.ChanGainsIM

        """
        return glx.ChanGainsIM(self._glx_meta)

    # get signal

    def __getitem__(self, item):
        """get raw data, without channel index remapping and time aligning.
        data shape (channels, time_steps)

        >>> glx_data = Glx(...)
        >>> data = glx_data[np.arange(10), 0:(60 * glx_data.sample_rate)]

        Parameters
        ----------
        item
            index of channels and time_steps

        Returns
        -------
        ndarray
            data with shape (channels, time_steps)

        """
        return self._glx_data[item]

    @property
    def data(self):
        return self._glx_data

    def get_data(
        self, channel_index=None, time_range: Union[slice, Tuple[float, float]] = None
    ):
        """get data with channel index remapping and time aligning.

        Parameters
        ----------
        channel_index : scalar, array-like, optional
            channel index, None for all channels.
        time_range : slice, tuple of float, optional
            time range in second. None for all sections.

        Returns
        -------
        ndarray
            data with shape (channels, time_steps)

        """
        channel_index = self.channel_map(channel_index)

        if time_range is None:
            time_range = slice(None, None)
        else:
            time_range = self.time_slice(time_range)

        return self._glx_data[channel_index, time_range]

    # sync channel

    @property
    def sync_channel(self) -> int:
        """Get sync-signal channel index."""
        sync_channel = glx.ChannelCountsIM(self._glx_meta)  # AP, LF, SY
        return sync_channel[0] + sync_channel[1]  # sync channel index

    # shank map

    def shank_map(self) -> ShankMap:
        """Load imroTbl data from meta file."""
        return load_imro(self._glx_meta['imroTbl'])

    # channel mapping

    def channel_map(self, channel_index=None) -> np.ndarray:
        """Remap channel index from channel number (use by Kilosort) to channel index.

        Parameters
        ----------
        channel_index : scalar, array-like, optional
            channel indexes

        Returns
        -------
        channel_index : array
            transform channel index array

        """
        channel_map = self._channel_map

        if channel_map is None:
            if channel_index is None:
                _, ch, _ = glx.ChannelCountsIM(self._glx_meta)  # AP, LF, SY
                return np.arange(ch)
            else:
                return np.atleast_1d(channel_index)

        else:
            return channel_map.indexes(channel_index)

    def set_channel_map(self, path: Union[str, Path]):
        """set probe-channel mapping data.

        The channel index used by Kilosort (or others spike sorting software) is different
        from the raw glx data which was generated by neuropixels acquisition system, where
        toolbox on the nerf-cluster dropped the broken channel defined in `.channelmap` file.
        When we use the raw glx data with the sorted data, we need to take care of the channel
        index re-mapping issue. If you ignore this issue, you would see amplitude strength of
        some signals are smaller than others.

        .. note:: Ony Kilosort (not Kilosort2) tested.

        Parameters
        ----------
        path : str, Path
            channelmap filepath

        Returns
        -------
        ChannelMap
            ChannelMap instance

        """
        # print(f'use channelmap {path}')
        # TODO check in Kilosort 2
        self._channel_map = ChannelMap.load(path)
        return self._channel_map
