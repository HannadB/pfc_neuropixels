"""
============================================================================
Kilosort Result data class (:mod:`fklab.spikes.Kilosort.utilities_kilosort`)
============================================================================

.. currentmodule:: fklab.spikes.Kilosort

"""

__all__ = ["KiloSortResult"]

from pathlib import Path

import numpy as np
from scipy.signal import filtfilt
from scipy.signal import firwin
from scipy.signal import kaiserord

from fklab import events
from fklab.io.spikeGLX import ChannelMap
from fklab.io.spikeGLX import load_raw_data
from .cluster_info import ClusterInfoV1, ClusterInfoV2


class KiloSortResult:
    """Wrapp the Kilosort Result files.

    Attributes
    ----------
    para_file : Union[str, Path]
        Path to the params.py file given in output of Kilosort

    Usage:

    load kilosort result.

    >>> result = KiloSortResult.load('path-to-paras.py')

    get spike time (in second) for cluster `c`

    >>> result.time_sec(result.get_spike_time(result.get_spike_for_cluster(c)))

    Require files and relate properties, methods:

    1.  params.py
        kilosort parameter

    2.  cluster_groups.[ct]sv
        Phy cluster result.
        It recorded which group do the clusters belong to, either 'good', 'mua', 'noise' or 'unsorted'.
        **path property** cluster_group_file
        **data property** cluster_group
        **method** get_good_cluster_group()

    3.  cluster_info.tsv
        Phy cluster result (only for new version).
        It record not only the `cluster_groups.csv` ('group' column) has, but also the 'amp', 'channel', 'depth',
        'firing rate', 'n_spikes' and 'shank'.
        **path property** cluster_info_file
        **data property** cluster_info

    4.  channel_map.npy
        (N,) array, map channel index to channel number
        **path property** channel_map_file
        **data property** channel_map

    5.  channel_positions.npy
        (N, 2) array, map channel index to channel pos x and y (depth)
        **path property** channel_pos_file
        **data property** channel_pos
        **method** get_channel_pos(channel)

    6.  spike_times.npy
        (N,) array, map spike index to time stamp
        **path property** spike_time_file
        **data property** spike_time
        **method** get_spike_time(spike)

    7.  spike_amplitudes.npy
        (N,) array, map spike index to amplitudes
        **path property** spike_amplitudes_file
        **data property** spike_amplitudes
        **method** get_spike_amplitudes(spike)

    8.  spike_clusters.npy
        (N,) array, map spike index to cluster ID
        **path property** spike_cluster_file
        **data property** spike_cluster
        **method** get_spike_cluster(spike)

    9.  spike_templates.npy
        (N,) array, map spike index to spike template ID
        **path property** spike_template_file
        **data property** spike_template
        **method** get_spike_template(spike)

    10. templates.npy
        (N, sample_number, channel_locations) array
        **path property** template_data_file
        **data property** template_data

    11. whitening_mat{,_inv}.npy
        (N, N) array. whiten matrix
        **path property** whitening_mat_file
        **path property** whitening_invmat_file
        **data property** whitening_mat
        **data property** whitening_invmat


    12. <channel_data_file> (*.dat)
        (channel_number, time_stamp) array
        set by the `params.py`
        **path property** channel_data_file
        **data property** channel_data


    Unrecognised data file:

    * pc_feature_ind.npy
    * pc_features.npy
    * similar_templates.npy
    * template_feature_ind.npy
    * template_features.npy
    * templates_ind.npy
    * templates_unw.npy

    Different between Kilosort and Kilosort2:

    1.  new `cluster_KSLabel.tsv`
        a Kilosort2 labled cluster list, and make user could skip Phy manipulation step.

    # TODO and then?


    Data transform:

    1.  cluster_id -> [spike_id]
        get_spike_for_cluster()

    2.  cluster_id -> template_id
        get_template_for_cluster()

    3.  template_id -> [channel_id]
        get_channels_for_template()

    4.  cluster_id -> channel_id*
        get_channel_for_cluster()

    """

    CLUSTER_GROUP = ("good", "mua", "noise", "unsorted")

    _cluster_group_file = (
        "cluster_group.tsv",
        "cluster_groups.csv",
        "cluster_KSLabel.tsv",
    )
    _cluster_info_file = "cluster_info.tsv"
    _channel_map_file = "channel_map.npy"
    _channel_pos_file = "channel_positions.npy"
    _spike_time_file = "spike_times.npy"
    _spike_cluster_file = "spike_clusters.npy"
    _spike_amplitudes_file = "amplitudes.npy"
    _spike_template_file = "spike_templates.npy"
    _template_data_file = "templates.npy"
    _whitening_mat_file = "whitening_mat.npy"
    _whitening_invmat_file = "whitening_mat_inv.npy"

    __slots__ = (
        "_project_root",
        "_parameter_file",
        # lazy attribute
        "_cluster_group",
        "_cluster_info",
        "_channel_map",
        "_channel_pos",
        "_spike_time",
        "_spike_cluster",
        "_spike_amplitudes",
        "_spike_template",
        "_template_data",
        "_whitening_mat",
        "_whitening_invmat",
        # lazy parameter
        "_channel_data",
        "_channel_data_file",
        "_channel_number",
        "_channel_dtype",
        "_channel_offset",
        "_channel_sample_rate",
        "_channel_hp_filtered",
    )

    @classmethod
    def load(cls, parameter_file):
        """Load kilosort result."""
        # remove cache mechanism, but keep this function for Compatibility.
        return KiloSortResult(parameter_file)

    def __init__(self, para_file):
        # validate para_file
        para_file = Path(para_file)
        para_file = para_file.absolute()
        if not para_file.exists():
            raise FileNotFoundError(str(para_file))

        # path
        self._project_root = para_file.parent
        self._parameter_file = para_file

        # lazy attribute from data file
        self._cluster_group = None
        self._cluster_info = None
        self._channel_map = None
        self._channel_pos = None
        self._spike_time = None
        self._spike_cluster = None
        self._spike_amplitudes = None
        self._spike_template = None
        self._template_data = None
        self._whitening_mat = None
        self._whitening_invmat = None
        self._channel_data = None
        # TODO channel_shank
        # TODO channel_probe
        # TODO template_similar
        # TODO feature
        # TODO template_feature

        # lazy parameter from parameter file
        self._channel_data_file = None
        self._channel_number = 0
        self._channel_dtype = "int16"
        self._channel_offset = 0
        self._channel_sample_rate = 0.0
        self._channel_hp_filtered = False

        # load parameters from parameter file
        self._load_parameter_file()

    def _load_parameter_file(self):
        var = {}
        exec(self._parameter_file.read_text(), {}, var)
        self._channel_data_file = var["dat_path"]
        self._channel_number = int(var["n_channels_dat"])
        self._channel_dtype = var["dtype"]
        self._channel_offset = var["offset"]
        self._channel_sample_rate = float(var["sample_rate"])
        self._channel_hp_filtered = bool(var["hp_filtered"])

    @property
    def parameter_file(self):
        """Give the filename where the parameters are saved."""
        return self._parameter_file

    @property
    def channel_number(self):
        return self._channel_number

    @property
    def sample_rate(self):
        return self._channel_sample_rate

    @property
    def total_step(self):
        """Give the total index time."""
        try:
            return self.channel_data.shape[1]
        except FileNotFoundError:
            return self.spike_time[-1]

    @property
    def total_duration(self):
        """Give the total time in sec."""
        return self.total_step / self.sample_rate

    # time unit transform

    def time_step(self, time_sec):
        """Transform the time in sec in index number.

        Parameters
        ----------
        time_sec: float or array-like
            second

        Returns
        -------
        time_step: int or array-like
        """
        if time_sec is None:
            return None

        if isinstance(time_sec, (int, float)) or np.isscalar(time_sec):
            return int(time_sec * self._channel_sample_rate)
        else:
            return (np.array(time_sec) * self._channel_sample_rate).astype(np.int)

    def time_sec(self, time_step):
        """Transform the time in index number in sec.

        Parameters
        ----------
        time_step: int or array-like

        Returns
        -------
        time_sec: float or array-like
            second. None if `time_step` is None
        """
        if time_step is None:
            return None

        if isinstance(time_step, (int, float)) or np.isscalar(time_step):
            return time_step / self._channel_sample_rate
        else:
            return np.array(time_step) / self._channel_sample_rate

    # data file path

    def _get_path(self, path):
        if isinstance(path, str):
            path = [path]

        p = first_exist(self._project_root, path)

        if p is not None:
            return p

        raise FileNotFoundError(path[0])

    @property
    def cluster_group_file(self):
        """Give the filename where cluster group are defined."""
        return self._get_path(self._cluster_group_file)

    @property
    def cluster_info_file(self):
        """Give the filename where cluster info are defined."""
        return self._get_path(self._cluster_info_file)

    @property
    def channel_map_file(self):
        """Give the filename where the channelmap is defined."""
        return self._get_path(self._channel_map_file)

    @property
    def channel_data_file(self):
        """Give the filename where the channel data are saved."""
        return self._get_path(self._channel_data_file)

    @property
    def channel_pos_file(self):
        """Give the filename where the position of each channel are defined."""
        return self._get_path(self._channel_pos_file)

    @property
    def spike_time_file(self):
        """Give the filename where spike time are saved."""
        return self._get_path(self._spike_time_file)

    @property
    def spike_amplitudes_file(self):
        """Give the filename where the spike amplitude is saved."""
        return self._get_path(self._spike_amplitudes_file)

    @property
    def spike_cluster_file(self):
        """Give the filename where the spike cluster are defined."""
        return self._get_path(self._spike_cluster_file)

    @property
    def spike_template_file(self):
        """Give the filename where the spike template are defined."""
        return self._get_path(self._spike_template_file)

    @property
    def template_data_file(self):
        """Give the filename where the template data are defined."""
        return self._get_path(self._template_data_file)

    @property
    def whitening_mat_file(self):
        """Give the filename where the whitening matrice is saved."""
        return self._get_path(self._whitening_mat_file)

    @property
    def whitening_invmat_file(self):
        """Give the filename where the inverse whitening matrice is saved."""
        return self._get_path(self._whitening_invmat_file)

    # data property

    @property
    def cluster_info(self):
        """Give the cluster info.

        because cluster info file only be generated in newer Phy version,
        which the Phy version on nerf-cluster doesn't generate this file.
        We want to keep the loading result by using FileNotFoundError,
        instead of using None which used for un-loaded state.
        """
        if self._cluster_info is None:
            self._cluster_info = self._load_cluster_info()

        if isinstance(self._cluster_info, FileNotFoundError):
            return None
        else:
            return self._cluster_info

    def _load_cluster_info(self):
        try:
            return (
                ClusterInfoV1.load(self.cluster_info_file)
                if self.cluster_info_file.suffix == ".csv"
                else ClusterInfoV2.load(self.cluster_info_file)
            )
        except FileNotFoundError as e:
            return e

    @property
    def cluster_group(self):
        """Give the cluster group."""
        if self._cluster_group is None:
            self._cluster_group = self._load_cluster_group()

        return self._cluster_group

    def get_cluster_group(self, group: str):
        """Give one particular cluster group.

        Parameters
        ----------
        group: str
        """
        return [k for k, v in self.cluster_group.items() if v == group]

    def get_good_cluster_group(self):
        """Give a list of all cluster group labelled good - need to have PHY result first."""
        return [k for k, v in self.cluster_group.items() if v == self.CLUSTER_GROUP[0]]

    def _load_cluster_group(self):
        f = self.cluster_group_file

        # no matter csv or tsv, they all use tab as splitter.
        split = "\t"

        ret = {}
        with f.open("r") as f:
            for line in f:
                part = line.strip().split(split)

                try:
                    cluster_id = int(part[0])
                    cluster_grp = part[1]
                except (ValueError, IndexError):
                    pass

                else:
                    ret[cluster_id] = cluster_grp

        return ret

    @property
    def channel_map(self):
        """Give the channelmap.

        Returns
        -------
        channel_map: 1-D array
            array[channel_index] = channel_id

        """
        if self._channel_map is None:
            self._channel_map = np.load(self.channel_map_file)
        return self._channel_map

    @property
    def channel_pos(self):
        """Give the position of each channel.

        Returns
        -------
        channel_pos: array_like
            channel position array, channel_pos[channel_index] = [x, y (depth)]

        """
        if self._channel_pos is None:
            self._channel_pos = np.load(self.channel_pos_file)
        return self._channel_pos

    def get_channel_pos(self, channel_id):
        return self.channel_pos[channel_id]

    def get_near_channels(self, channel_id, count=1):
        """Give the nearest channels from a specific channel.

        Parameters
        ----------
        channel_id
        count

        Returns
        -------
        channel_ids

        References
        ----------
        phylib.io.model.get_closest_channels()

        """
        x = self.channel_pos[:, 0]
        y = self.channel_pos[:, 1]
        x0, y0 = self.channel_pos[channel_id]
        d = (x - x0) ** 2 + (y - y0) ** 2
        return np.argsort(d)[:count]

    @property
    def channel_shank(self):
        info = self.cluster_info
        if info is not None:
            return info.shank

        # TODO load channel_shank_file
        return np.zeros(self.channel_number, dtype=np.int32)

    @property
    def spike_time(self):
        """Give the spike time.

        Returns
        -------
        spike_time: array_like
            spike at time_step. spike_time[spike_index] = time_step

        """
        if self._spike_time is None:
            self._spike_time = np.load(self.spike_time_file)  # [:, 0]
        return self._spike_time.flatten()

    def get_spike_time(self, spike_id):
        if isinstance(spike_id, int) or np.isscalar(spike_id):
            return int(self.spike_time[spike_id])
        else:
            return self.spike_time[spike_id]

    def get_spike_event(self, spike_id):
        """Get spike event as fklab.events.event.Event.

        Parameters
        ----------
        spike_id

        Returns
        -------
        fklab.events.event.Event

        """
        from fklab.events.event import Event

        return Event(self.get_spike_time(spike_id))

    def mask_for_spike_in_time_slice(self, time_slice=None, time_second=False):
        if time_slice is None:
            return np.ones_like(self.spike_time, dtype=bool)

        elif len(time_slice) != 2:
            raise ValueError(f"illegal time_slice value: {time_slice}")

        else:
            if time_second:
                time_slice = self.time_step(time_slice)

            return np_in_range(self.spike_time, (time_slice[0], time_slice[1]))

    @property
    def spike_cluster(self):
        """Give all spike clusters.

        Returns
        -------
        spike_cluster: array_like
            spike belong cluster. spike_cluster[spike_index] = cluster_id

        """
        if self._spike_cluster is None:
            self._spike_cluster = np.load(self.spike_cluster_file).ravel()
        return self._spike_cluster

    def get_spike_cluster(self, spike_id):
        if isinstance(spike_id, int) or np.isscalar(spike_id):
            return int(self.spike_cluster[spike_id])
        else:
            return self.spike_cluster[spike_id]

    @property
    def spike_amplitudes(self):
        """Give all spike amplitudes.

        Returns
        -------
        spike_amplitudes: array_like
            spike amplitudes, spike_amplitudes[spike_index] = amplitudes (unit: ???)

        """
        if self._spike_amplitudes is None:
            self._spike_amplitudes = np.load(self.spike_amplitudes_file)
        return self._spike_amplitudes

    def get_spike_amplitudes(self, spike_id):
        if isinstance(spike_id, int) or np.isscalar(spike_id):
            return self.spike_amplitudes[spike_id][0]
        else:
            return self.spike_amplitudes[spike_id, 0]

    @property
    def spike_template(self):
        """Give all spike template.

        Returns
        -------
        spike_template: array_like
            spike belong template. spike_template[spike_index] = [template_index]

        """
        if self._spike_template is None:
            self._spike_template = np.load(self.spike_template_file)
        return self._spike_template

    def get_spike_template(self, spike_id):
        if isinstance(spike_id, int) or np.isscalar(spike_id):
            return int(self.spike_template[spike_id, 0])
        else:
            return self.spike_template[spike_id, 0]

    @property
    def template_data(self):
        """Load templates.

        Returns
        -------
        template_data:
            with shape (template_ids, sample_number, channel_number)

        References
        ----------
        phylib.io.model.TemplateModel._load_templates()

        """
        if self._template_data is None:
            self._template_data = np.load(self.template_data_file)
        return self._template_data

    @property
    def whitening_mat(self):
        """Load whitening matrice.

        Returns
        -------
        matrix:
            with shape (channel_number, channel_number)

        References
        ----------
        phylib.io.model.TemplateModel._load_wm()
        https://en.wikipedia.org/wiki/Whitening_transformation

        """
        if self._whitening_mat is None:
            self._whitening_mat = np.load(self.whitening_mat_file)
        return self._whitening_mat

    @property
    def whitening_invmat(self):
        """Load the inverse whitening matrice.

        Returns
        -------
        matrix:
            with shape (channel_number, channel_number)

        References
        ----------
        phylib.io.model.TemplateModel._load_wmi()
        https://en.wikipedia.org/wiki/Whitening_transformation

        """
        if self._whitening_invmat is None:
            self._whitening_invmat = np.load(self.whitening_invmat_file)
        return self._whitening_invmat

    def unwhiten(self, x, channel_ids=None):
        """Give unwhitened data.

        Parameters
        ----------
        x
        channel_ids: 1-D sequences, optional

        References
        ----------
        phylib.io.model.TemplateModel._unwhiten()

        """
        m = self.whitening_invmat
        if channel_ids is not None:
            m = m[np.ix_(channel_ids, channel_ids)]
        return np.dot(x, m)

    @property
    def channel_data(self):
        """Load the data for each channel.

        Returns
        -------
        channel_data: matrix
            with shape (time_step, channel_number)

        """
        if self._channel_data is None:
            self._channel_data = self._load_channel_data()
        return self._channel_data

    def _load_raw_data_dat(self, file, dtype=np.int16, offset=0, mode="r"):

        if not isinstance(dtype, np.dtype):
            dtype = np.dtype(dtype)
        data = np.memmap(file, dtype=dtype, mode=mode, offset=offset)
        n, *_ = data.shape
        return np.transpose(data.reshape(n // self._channel_number, self._channel_number))

    def _load_raw_data_bin(self, file):

        # missing_channel = self.channel_data_map.missing_probe()
        missing_channel = None
        raw_data = load_raw_data(file)
        if missing_channel:
            return np.delete(raw_data, list(missing_channel), axis=0)
        else:
            return raw_data

    @property
    def channel_data_map(self):
        """Load a full channel map (include probe, position information).

        Returns
        -------
        ChannelMap

        """
        return ChannelMap.load(self.channel_data_file)

    def _load_channel_data(self):
        data_file = self.channel_data_file

        if ".dat" in data_file.suffix:
            dtype = np.dtype(self._channel_dtype) if self._channel_dtype else np.int16
            offset = int(self._channel_offset) if self._channel_offset else 0
            return self._load_raw_data_dat(data_file, dtype=dtype, offset=offset)
        elif ".bin" in data_file.suffix:
            return self._load_raw_data_bin(data_file)
        else:
            raise (TypeError("The data file format is not yet implemented"))

    # combine methods

    def get_spike_for_cluster(self, cluster_id):
        """Get every spike in a cluster.

        Parameters
        ----------
        cluster_id: int

        Returns
        -------
        spike_ids:
            list of spike IDs.
        """
        return np.arange(0, len(self.spike_cluster))[self.spike_cluster == cluster_id]

    def get_template_for_cluster(self, cluster_id):
        """Get all templates in a cluster.

        Parameters
        ----------
        cluster_id

        Returns
        -------
        template_id

        References
        ----------
        phy.apps.base.TemplateMixin.get_template_for_cluster()

        """
        if isinstance(cluster_id, int) or np.isscalar(cluster_id):
            return self._get_template_for_cluster(cluster_id)
        else:
            return np.array(
                [self._get_template_for_cluster(c) for c in cluster_id], dtype=np.int
            )

    def _get_template_for_cluster(self, cluster_id):
        spike_ids = self.get_spike_for_cluster(cluster_id)
        template_id_seq = self.get_spike_template(spike_ids)
        template_ids, id_count = np.unique(template_id_seq, return_counts=True)
        return template_ids[np.argmax(id_count)]

    def get_channels_for_template(self, template_id, count=1, sort_channel=True):
        """Get all channels in a template.

        Parameters
        ----------
        template_id: int
        count: int
            channel count
        sort_channel: bool
            sort the channel according the decreasing amplitude

        Returns
        -------
        channel_ids
            list of channel IDs which fit the template

        References
        ----------
        phylib.io.model.TemplateModel._get_template_dense()
        phylib.io.model.TemplateModel._find_best_channels()

        """
        weight = self.template_data[template_id]
        template = self.unwhiten(weight).astype(
            np.float32
        )  # shape: (channel_number, channel_number)

        # get max amplitude
        amplitude = np.amax(template, axis=0) - np.amin(
            template, axis=0
        )  # shape: (channel_number,)

        # get most significant channel
        channel = np.argmax(amplitude)
        max_amplitude = amplitude[channel]

        # get those channel has max_amplitude%
        peak_channels = np.nonzero(amplitude >= 0 * max_amplitude)[0]

        # find nearby channels
        near_channels = self.get_near_channels(channel, count=count)
        assert channel in near_channels

        # XXX skip channel shank

        #
        channel_ids = np.intersect1d(peak_channels, near_channels)

        if sort_channel:
            # sort channel by decreasing amplitude
            channel_sort = np.argsort(amplitude[channel_ids])[::-1]
            return channel_ids[channel_sort]
        else:
            return channel_ids

    def get_channel_for_cluster(self, cluster_id, count: int = 1):
        """Get all channels in a cluster.

        Parameters
        ----------
        cluster_id
        count

        Returns
        -------
        channel_ids:
            list of channel IDs which the cluster belong to.
        """
        if count <= 0:
            raise ValueError()

        info = self.cluster_info

        if info is not None and count == 1:
            if isinstance(cluster_id, int) or np.isscalar(cluster_id):
                return info.channel[info.id == cluster_id][0]
            else:
                return np.array(
                    [info.channel[info.id == c][0] for c in cluster_id], dtype=np.int
                )

        else:
            template = self.get_template_for_cluster(cluster_id)

            if isinstance(cluster_id, int) or np.isscalar(cluster_id):
                ret = self.get_channels_for_template(template, count=count)
                return ret[0] if count == 1 else ret
            else:
                ret = np.array(
                    [self.get_channels_for_template(t, count=count) for t in template],
                    dtype=np.int,
                )
                return ret[:, 0] if count == 1 else ret

    def get_spike_count_for_cluster(self, cluster_id, time_slice=None, time_second=False):
        """Get the number of spikes in a cluster.

        Parameters
        ----------
        cluster_id: int
        time_slice : (int,int), opt
            slice of index time

        time_second: (int, int), opt
           slice of time in second

        Returns
        -------
        count
        """
        spike = self.mask_for_spike_in_time_slice(time_slice, time_second=time_second)

        if isinstance(cluster_id, int) or np.isscalar(cluster_id):
            count = np.count_nonzero(
                np.logical_and(spike, self.spike_cluster == cluster_id)
            )

        else:
            count = np.array(
                [
                    np.count_nonzero(np.logical_and(spike, self.spike_cluster == c))
                    for c in cluster_id
                ]
            )

        return count

    def get_fr_for_cluster(self, cluster_id, time_slice=None, time_second=False):
        """Get spike frequence for a cluster.

        Parameters
        ----------
        cluster_id: int
        time_slice : (int,int), opt
            slice of index time

        time_second: (int, int), opt
           slice of time in second

        Returns
        -------
        frequence

        """
        count = self.get_spike_count_for_cluster(
            cluster_id, time_slice, time_second=time_second
        )

        if time_slice is None:
            duration = self.total_duration

        else:
            if time_second:
                duration = time_slice[1] - time_slice[0]
            else:
                duration = (time_slice[1] - time_slice[0]) / self.sample_rate
        return count / duration

    def _construct_filter(self, band=None, transition_width=0.01):
        """Construct bandpass filter taps.

        Parameters
        ----------
        band : [start, end]
            define the frequency band of the filter

        transition_width : scalar
            attentuation of the signal outside the bandpass

        Returns
        -------
        taps : 1d array

        """
        if not band:
            band = [300.0, 6000.0]

        # construct the filter:
        width = np.diff(band) * transition_width
        numtaps, beta = kaiserord(60, width / (0.5 * self._channel_sample_rate))
        return firwin(
            numtaps,
            band,
            window=("kaiser", beta),
            pass_zero=False,
            scale=False,
            nyq=0.5 * self._channel_sample_rate,
        )

    def _get_spike_waveform(self, channel, spike_time, filter_taps=None, filtering=True):
        """Filter and extract portion of a signal around provided index.

        Step 1: the signal is cut to the minimum size of the filter
        Step 2: the signal window is filtered
        Step 3: the signal is cutted again to the window size specified in input
        Step 4: the offset (mean) is removed from the window

        Parameters
        ----------
        channel : int
               index of the channel to filter
        spike_index : int
               sample where to find the spike

        Returns
        -------
        filt_segment : 1d array
            filtered segment of the signals around provided index

        """
        if filtering:
            if filter_taps is None:
                self._construct_filter()

            # min number of samples for using filtfilt
            min_samples = len(filter_taps) * 3
            # always have even N
            N = min_samples + 1
            N = N + (N + 2) % 2
            if spike_time < N / 2:
                non_filt_segment = np.pad(
                    self.channel_data[channel][0 : int(spike_time + N / 2)],
                    (int(N), 0),
                    "constant",
                    constant_values=0,
                )
                spike_time = spike_time + N

            elif len(self.channel_data[channel]) - spike_time < N / 2:
                non_filt_segment = np.pad(
                    self.channel_data[channel][
                        int(spike_time - N / 2) : len(self.channel_data[channel]) - 1
                    ],
                    (0, int(N)),
                    "constant",
                    constant_values=0,
                )
                spike_time = spike_time + N
                non_filt_segment = non_filt_segment[
                    int(spike_time - N / 2) : int(spike_time + N / 2)
                ]

            else:

                non_filt_segment = self.channel_data[channel][
                    int(spike_time - N / 2) : int(spike_time + N / 2)
                ]

            filt_signal = filtfilt(filter_taps, 1, non_filt_segment)

            return filt_signal
        else:
            return self.channel_data[channel], spike_time

    def cluster_contamination(self, spike_train, refractory_period=0.002):
        """Give the cluster contamination.

        Parameters
        ----------
        spike_train : 1d array
             spike times
        refractory_period : int
            refractory period

        Returns
        -------
        contamination : float
             % of spikes following within the refractory period of another
        isi : 1d array
             inter spike intervals

        """
        isi = events.event_intervals(spike_train)[0][:-1]
        within_refractory = np.histogram(isi, bins=[0, refractory_period])[0][0]

        contamination = within_refractory / len(isi) * 100

        return contamination, isi


def np_in_range(a, *value_range):
    if len(value_range) == 1:
        r = value_range[0]
        return np.logical_and(r[0] <= a, a <= r[1])
    else:
        return np.logical_or.reduce(
            tuple(np.logical_and(r[0] <= a, a <= r[1]) for r in value_range)
        )


def first_exist(root, file_list):
    for file in file_list:
        p = root / file
        if p.exists():
            return p

    return None
