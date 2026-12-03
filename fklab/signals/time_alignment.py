"""
====================================================
Time Alignment (:mod:`fklab.signals.time_alignment`)
====================================================

.. currentmodule:: fklab.signals.time_alignment

Time alignment between two recording system base on their synchronize channel signal.
"""
import warnings
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Set
from typing import Tuple
from typing import TypeVar
from typing import Union
from typing import overload

import h5py
import matplotlib.pyplot as plt
import numpy as np
from fklab.segments import Segment
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter

__all__ = [
    "TimeAlignment",
    # helper function
    "as_sync_data",
    # for analysis plotting
    "plot_sync_pulse",
    "plot_time_alignment_result",
    # for testing
    "RepeatRandomSequenceGenerator",
    "generate_example",
]

T = TypeVar("T")
PULSE = Tuple[Optional[float], Optional[float]]
missing = object()


def as_sync_data(data: np.ndarray) -> np.ndarray:
    """
    Transform (time, signal) sync data form into (onset, offset) sync data form.

    Parameters
    ----------
    data
        (N, 2) array with columns: time and signal.

    Returns
    -------
    sync_data
        data format used by TimeAlignment. (N, 2) array with columns: onset time and offset time.

    """
    if data.ndim != 2:
        raise ValueError('dimension not 2')
    if data.shape[1] != 2:
        raise ValueError('not (N, 2) array')

    ret = []
    pulse = 0
    raising_time = -1
    for time, signal in data:
        if pulse == 0 and signal > 0:
            raising_time = time
            pulse = signal
        elif pulse > 0 and signal == 0:
            ret.append((raising_time, time))
            pulse = 0
    return np.array(ret)


class TimeAlignment:
    """Time alignment between two recording system base on their synchronize channel signal.

    **Usage Example**

    1.  Create a TimeAlignment object.

        load synchronize signal data from Neuralynx Event file.

        >>> from fklab.io.neuralynx.nlx_sync import nlx_retrieve_event, nlx_start_recording_time
        >>> nyx_file = Path('...')
        >>> nyx_data = nlx_retrieve_event(nyx_file) - nlx_start_recording_time(nyx_file)

        load synchronize signal data from Neuropixels data file

        >>> from fklab.io.spikeGLX.glx_sync import glx_extra_sync_signal
        >>> glx_file = Path('...')
        >>> glx_data = glx_extra_sync_signal(glx_file)

        create TimeAlignment object.

        >>> ta = TimeAlignment('nyx', nyx_data, 'glx', glx_data) # vararg style
        >>> ta = TimeAlignment({'nyx': nyx_data, 'glx': glx_data}) # dict style

        Here we give the first data a label 'nyx' and the second data a label 'npx'. Those
        labels give user a meaningful name of this data, and make easy of time value transforming.

        The nyx_data and glx_data are 2D matrix with shape (N, 2) contains (time_start, time_end),
        TimeAlignment accept numpy.array and Segment if both are synchronize signal like data.

    2.  get spike time for cluster 100, and transform it into neuralynx time domain

        >>> from fklab.spikes.Kilosort.utilities_kilosort import KiloSortResult
        >>> ks = KiloSortResult('.../params.py') # load kilosort result
        >>> spike_t = ta.time_map('nyx', ks.time_sec(ks.get_spike_time(ks.get_spike_for_cluster(100))))

    3.  get correct slice of Neuropixels with certain time range

        >>> from fklab.io.spikeGLX.utilities_glx import Glx
        >>> time_range = (1, 10) # from 1 to 10 second
        >>> glx = Glx('.../*.bin') # load Neuropixels data
        >>> data = glx.data[:, ta.time_map('npx', time_range)]

        If you load bin use readSGLX instead of utilities_glx:

        >>> from fklab.io.spikeGLX import readSGLX
        >>> glx_meta = readSGLX.readMeta('.../*.meta')
        >>> glx_fs = readSGLX.SampRate(glx_meta)
        >>> glx_data = readSGLX.load_raw_data('.../*.bin')
        >>> time_range = (1, 10) # from 1 to 10 second
        >>> time_range_npx = ta.time_map('npx', time_range)
        >>> time_slice_npx = slice(int(time_range_npx[0] * glx_fs), int(time_range_npx[1] * glx_fs))
        >>> data = glx_data[:, time_slice_npx]

    4.  work with Segment.

        >>> run_seg = Segment.fromlogical(...)
        >>> run_seg_npx = ta.time_map('npx', run_seg)

    5.  save/load

        It use hdf5 format.

        >>> ta.save('save.h5')
        >>> ta = TimeAlignment.load('save.h5')

        Be careful that TimeAlignment does not store the filepath where the data load from,
        so make sure your saving path or the filename contain enough information about that.

    **Time Alignment for N>2 recording systems**

    create and using a TimeAlignment object with N>2 recording date almost as same as
    above examples, except

    1.  Create a TimeAlignment object.

        You need to provide N data, of course.

        >>> ta = TimeAlignment('A', data_a, 'B', data_b, 'C', data_c) # vararg style
        >>> ta = TimeAlignment({'A': data_a, 'B': data_b, 'C': data_c}) # dict style

    2.  Time mapping function.

        You need to specific the source/from_label and destination/to_label.

        >>> fab = ta.time_map('A', 'B')
        >>> t_b = ta.time_map('A', t_a, 'B')

    **Data Format**

    1.  input sync data.

        TimeAlignment requires synchronize data which is a (N, 2) array with columns onset time and offset
        time respectively.

        ::

            [[o1, f1],
             [o2, f2],
             ...
             [oN, fN]]

        If you have a synchronize data which is a (N, 2) array with columns time and signal respectively,
        you can call the helper function `as_sync_data` to transform into TimeAlignment used form.

        >>> sync
        [[t1, 0],
         [t2, 1],
         ...
         [tM, 1],
         [tN, 0]]
        >>> as_sync_data(sync)
        [[t2, t3],
         ...
         [tM, tN]]

    2.  saved result

        We save TimeAlignment result into hdf5 format.
        (notation: `.attr`, '/path', '<label>')

        ::

            /
            |_ .align_mode              # MODE
            |_ .align_min_length
            |_ .align_gap_threshold
            |_ /sync_data               # raw data
            |  |_ /<label>              #   (N, 2) array
            |_ /sync_pulse              # pulse inforation
            |  |_ /<label>              #   (onset_interval, offset_width)
            |_ /sync_valid              # valid pulse mask
            |  |_ /<label>
            |_ /sync_align
              |_ /<index>.key           # label pair: (ref_idx, obj_idx)
              |_ /<index>.dat           # alignment result: (N, 4) array,
                                        # (start_ref_index, start_obj_index, stop_ref_index, stop_obj_index)


    **Detail Usage**

    1.  Get the raw synchronize signal data

        >>> ta.get_sync_raw('nyx')

    2.  Get the synchronize signal data only contain valid pulise

        >>> ta.get_sync_valid('nyx')

    3.  Get pulse information.

        >>> ta.get_sync_pulse('nyx')
        (1, nan)

        It will return a tuple contain 2 numbers, which represent
        onset interval and offset pulse width respectively. If the number is NaN, it means
        this information is randomize, which should not be a constant meanful value.

        The non-NaN value is calculated from the median value of the distribution. You can
        set the actual value.

        >>> ta.sync_ref_valid = (1, np.nan)

        Be careful that during the pulse validating processing, TimeAlignment will exam this
        value to ensure it locates in the proper position of the distribution (30%~70%). If it
        fail, you will get a ValueError.

    4.  Get a valid segment/invalud gap

        >>> ta.get_sync_segment('nyx') # valid segments
        >>> ta.get_sync_gap('nyx') # invalid gaps

        Those return a 2D matrix with shape (N, 2) contains (time_start, time_stop).

        There also have a index version functions, which value in returned matrix are the indexes
        correspond to the relate raw synchronize signal data.

        >>> ta.get_sync_segment_index('nyx')
        >>> ta.get_sync_gap_index('nyx')

    5.  time alignment. You can get the result by

        >>> ta.sync_index_alignment('nlx', 'npx') # and
        >>> ta.sync_time_alignment('nlx', 'npx')

        It is a 2D matrix with shape (N, 4) contains (start_ref, start_obj, stop_ref, stop_obj).
        You can plot this result by:

        >>> for x1, y1, x2, y2 in ta.sync_time_alignment('nlx', 'npx'):
        ...     plt.plot([x1, x2], [y1, y2], color='k')

        If you want to reset alignment result, you can add keyword `force` to force reculcalate
        the alignment result:

        >>> ta.sync_index_alignment('nlx', 'npx', force=True)

    6.  time mapping function. You can transform the time from A domain to B domain:

        >>> ta.time_map('npx', 1) # from nlx time to npx time.
        >>> ta.time_map('nlx', 0) # and back

        You also can put array like time sequence, and you will get a numpy array back

        >>> ta.time_map('npx', (1, 2, 3, 4, 5))

        And also Segment.

        >>> seg = Segment.fromlogical(...)
        >>> seg_npx = ta.time_map('npx', seg)

        If you omit the second arguments, it will return a callable instance which
        works as same as above example except the label.

        >>> nlx2npx = ta.time_map('npx')
        >>> seg_npx = nlx2npx(seg)

        If you map a time from a invalid time (in gap), you will get a NaN.

        >>> assert ta.in_gap('nlx', t) # when t in gap
        >>> ta.time_map('npx', t) # NaN

    7.  label managing

        list all labels

        >>> ta.labels

        rename label. For example, rename 'nlx' to 'nyx'

        >>> ta.rename_label('nlx', 'nyx')

    8.  `**kwargs` in `__init__`.

        It could be `sync_{LABEL}_pulse`, `sync_pulse`, `sync_{LABEL}_valid` and `sync_valid`.
        For more detail, please see the document in `__init__`.

    **Time Alignment Result Analysis Example**

    1.  synchronize signal data

        use MODE_01 (constant onset interval, randomize pulse width) data as example.

        1.  onset interval distribution for reference recording system

            >>> sync_nlx = ta.get_sync_raw('nlx')
            >>> sync_nlx_int = np.diff(sync_nlx[:, 0])
            >>> plt.hist(sync_nlx_int, range=(0, 1.5), bins=100, alpha=0.5, log=True)

        2.  offset interval distribution for reference recording system

            >>> sync_nlx_width = sync_nlx[:, 1] - sync_nlx[:, 0]
            >>> plt.hist(sync_nlx_width, range=(0, 1), bins=100, alpha=0.5, log=True)

        3.  median filtered clock rate

            >>> clock_rate_nlx = ta.get_sync_clock_rate('nlx')
            >>> plt.plot(clock_rate_nlx, label='Neuralynx')

    2.  synchronize signal data gap information.

        Gap is detected according to the invalid onset interval (use MODE_01 as example).
        For any pulse whose intetval out of the distribution would be considered an invalud pulse,
        and a gap here.

        1.  calculate percentage of valid pulse

            >>> v = ta.get_valid_sync_mask('nlx')
            >>> np.sum(v) / len(v)

            or percentage of invalid pulse

            >>> np.sum(~v) / len(v)

        2.  plot gap happen time.

            >>> plot_sync_pulse(ta.get_sync_gap('nlx'), (0, 1), ax=plt.gca(), min_width=10)

            Here use `min_width=10` due to make the line visiable.

        3.  plot pulse width curve

            >>> sync_nlx = ta.get_sync_raw('nlx')
            >>> sync_nlx_t = sync_nlx[:, 0]
            >>> sync_nlx_w = sync_nlx[:, 1] - sync_nlx[:, 0]
            >>> plt.plot(sync_nlx_t, sync_nlx_w)

            you also can compare it with valided data

            >>> sync_nlx_v = ta.get_sync_valid('nlx')
            >>> sync_nlx_vt = sync_ref_v[:, 0]
            >>> sync_nlx_vw = sync_ref_v[:, 1] - sync_ref_v[:, 0]
            >>> plt.plot(sync_nlx_t, sync_nlx_w, ls=':')
            >>> plt.plot(sync_nlx_vt, sync_nlx_vw)

    3.  time alignment result

        >>> plot_time_alignment_result(ta, 'nlx', 'npx')

        This function also plot the gap on the figure.

    4.  cross correlation of pulse width.

        >>> plot_cross_correlation_result(ta, 'nlx', 'npx')

    Attributes
    ----------
    sync_mode
        time alignment mode. one of TimeAlignment.MODE_*
    align_min_length
        at least number of aligned time to be taken as aligned segment.
    align_gap_threshold
        the torrelence of the synchronize signal from different recording system. default 10 ms.
    """

    MODE_00 = "00"
    """constant onset interval, constant pulse width"""

    MODE_01 = "01"
    """constant onset interval, randomize pulse width"""

    MODE_10 = "10"
    """randomize onset interval, constant pulse width"""

    MODE_11 = "11"
    """randomize onset interval, randomize pulse width"""

    INTERVAL_THRESHOLD = (30, 70)

    # creating

    _sync_label: List[str]
    _sync_data: List[np.ndarray]
    _sync_pulse: List[PULSE]
    _sync_valid: List[Optional[np.ndarray]]
    _sync_align: Dict[Tuple[int, int], np.ndarray]

    def __init__(
        self,
        *sync_data,
        mode=MODE_01,
        align_min_length=10,
        align_gap_threshold=0.01,
        # internal use parameters
        **kwargs,
    ):
        """Create TimeAlignment instance.

        **Usage Example**

        >>> TimeAlignment('nyx', nyx_sync, 'npx', npx_sync) # vararg style
        >>> TimeAlignment({'nyx': nyx_sync, 'npx': npx_sync}) # dict style

        **kwargs**

        some internal properties, allowed pattern are.

        *   `sync_{LABEL}_pulse`

            pulse information. A tuple contain onset pulse interval and pulse width value.
            Use `None` to set undetermined yet. Use NaN to set it is randomize.

            >>> TimeAlignment(
            ...     'nyx', nyx_sync, 'npx', npx_sync,
            ...     sync_nyx_pulse=(1, np.nan),
            ...     sync_npx_pulse=(1, np.nan),
            ... )

        *   `sync_pulse`

            pulse information in dictionary form.

        *   `sync_{LABEL}_valid`

            the boolean mask of valid pulse.
            It is an internal use parameter for loading the data from file.

        *   `sync_valid`

            the boolean mask of valid pulse in dictionary form.
            It is an internal use parameter for loading the data from file.

        Parameters
        ----------
        sync_data
            should be vararg style (A_label, A_sync, B_label, B_sync, ...) or
            dictionary style {A_label: A_sync, B_label: B_sync, ...}.
        mode
            see class attributes
        align_min_length
            see class attributes
        align_gap_threshold
            see class attributes
        kwargs
            see description
        """
        # check mode
        if mode not in (self.MODE_00, self.MODE_01, self.MODE_10, self.MODE_11):
            raise ValueError(f"unknown mode : {mode}")
        self.sync_mode = mode

        # check label and sync data
        self._sync_label = []
        self._sync_data = []

        if len(sync_data) == 1 and isinstance(sync_data[0], dict):
            sync_data = sync_data[0]
            for _label, _data in sync_data.items():
                self._sync_data.append(self._check_sync_data(_label, _data))
                self._sync_label.append(_label)
        else:
            if len(sync_data) % 2 != 0:
                raise ValueError("vararg style needs even number of arguments")
            if len(sync_data) <= 2:
                raise RuntimeError(
                    f"too few data : {len(sync_data)}, at least 2 labels and 2 recording data"
                )

            for i in range(0, len(sync_data), 2):
                _label = str(sync_data[i])
                try:
                    self._index_of_label(_label)
                except ValueError:
                    self._sync_data.append(
                        self._check_sync_data(_label, sync_data[i + 1])
                    )
                    self._sync_label.append(_label)
                else:
                    raise ValueError(f"label duplicated : {_label}")

        # init other attributes
        total = len(self._sync_label)

        if mode == self.MODE_01:
            default_pulse = (None, np.nan)
        elif mode == self.MODE_10:
            default_pulse = (np.nan, None)
        elif mode == self.MODE_11:
            default_pulse = (np.nan, np.nan)
        else:
            default_pulse = (None, None)

        self._sync_pulse = [default_pulse] * total
        self._sync_valid = [None] * total
        self._sync_align = {}

        self.align_min_length = align_min_length
        self.align_gap_threshold = align_gap_threshold

        # keywords parameters
        for kw_name, kw_value in kwargs.items():
            if kw_name == "sync_pulse":
                if not isinstance(kw_value, dict):
                    raise TypeError(f"sync_pulse not a dict : {kw_value}")

                for _label, _value in kw_value.items():
                    _index = self._index_of_label(_label)
                    self._sync_pulse[_index] = self._check_sync_pulse(_label, _value)

            elif kw_name == "sync_valid":
                if not isinstance(kw_value, dict):
                    raise TypeError(f"sync_valid not a dict : {kw_value}")

                for _label, _value in kw_value.items():
                    _index = self._index_of_label(_label)
                    self._sync_valid[_index] = np.array(_value, dtype=bool)

            elif kw_name.startswith("sync_") and kw_name.endswith("_pulse"):
                _label = kw_name[5:-6]
                _index = self._index_of_label(_label)
                self._sync_pulse[_index] = self._check_sync_pulse(_label, kw_value)

            elif kw_name.startswith("sync_") and kw_name.endswith("_valid"):
                _label = kw_name[5:-6]
                _index = self._index_of_label(_label)
                self._sync_valid[_index] = np.array(kw_value, dtype=bool)

            else:
                raise ValueError(f"unknown keyword parameter : {kw_name}")

    @classmethod
    def _check_sync_data(cls, label: str, data):
        if isinstance(data, Segment):
            data = data.asarray()

        if not isinstance(data, np.ndarray):
            data = np.array(data)

        if data.ndim != 2 or data.shape[1] != 2:
            raise ValueError(f"{label} not a sync data like : {data.shape}")

        if np.count_nonzero(np.diff(data.flatten()) < 0) > 0:
            raise ValueError(f"{label} sync data has some pulse overlap")

        return data

    def _check_sync_pulse(self, label: str, value) -> PULSE:
        if isinstance(value, (int, float)):
            if self.sync_mode == self.MODE_01:
                return value, np.nan
            elif self.sync_mode == self.MODE_10:
                return np.nan, value
            elif self.sync_mode == self.MODE_11:
                return np.nan, np.nan
            else:
                raise ValueError(
                    f"{label} sync pulse with mode MODE_00 should give 2 float number"
                )
        elif isinstance(value, (tuple, list)):
            if len(value) != 2:
                raise ValueError(f"{label} sync pulse doesn't have 2 float number")
            if self.sync_mode == self.MODE_01:
                return value[0], np.nan
            elif self.sync_mode == self.MODE_10:
                return np.nan, value[0]
            elif self.sync_mode == self.MODE_11:
                return np.nan, np.nan
            else:
                return value[0], value[1]
        else:
            raise TypeError(f"{label} sync pulse doesn't a tuple of 2 floating number")

    def _index_of_label(self, label: str) -> int:
        try:
            return self._sync_label.index(label)
        except ValueError:
            # reset this error info
            pass

        # then re-raise
        raise ValueError(
            f"unknown label : {label}, should be one of " + ", ".join(self._sync_label)
        )

    def _switch_label(self, label: str) -> Tuple[str, str]:
        if len(self._sync_label) == 2:
            index = self._index_of_label(label)
            return self._sync_label[(index + 1) % 2], label
        else:
            raise ValueError("N>2 recording systems time alignment need 2 labels")

    # save/load

    def save(self, path: Union[str, Path]):
        """Save internal data to file.

        It save in '.h5' format, so make sure the path suffix with '.h5' to indicate
        the right format hint.

        This method do not store the filepath where the data load from. Make
        sure your saving path or the filename contain enough information about that.

        Parameters
        ----------
        path
            save path.

        """

        with h5py.File(path, "w") as f:
            f.attrs["align_mode"] = self.sync_mode
            f.attrs["align_min_length"] = self.align_min_length
            f.attrs["align_gap_threshold"] = self.align_gap_threshold
            f.attrs['label.size'] = len(self._sync_label)
            for i, label in enumerate(self._sync_label):
                f.attrs[f'label.{i}'] = label

            g = f.create_group("sync_data")
            for i, label in enumerate(self._sync_label):
                g.create_dataset(label, data=self._sync_data[i])

            g = f.create_group("sync_pulse")
            for i, label in enumerate(self._sync_label):
                g.create_dataset(label, data=self.get_sync_pulse(label))

            g = f.create_group("sync_valid")
            for i, label in enumerate(self._sync_label):
                g.create_dataset(label, data=self.get_valid_sync_mask(label))

            g = f.create_group("sync_align")
            for i, key in enumerate(self._sync_align.keys()):
                g.create_dataset(f"{i}.key", data=key)
                g.create_dataset(f"{i}.dat", data=self._sync_align[key])

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TimeAlignment":
        """Load internal data from file system.

        Parameters
        ----------
        path
            load path.

        Returns
        -------
        TimeAlignment
            time alignment result.
        """

        with h5py.File(path, "r") as f:
            sync_mode = f.attrs["align_mode"]
            align_min_length = f.attrs["align_min_length"]
            align_gap_threshold = f.attrs["align_gap_threshold"]

            if sync_mode == cls.MODE_01:
                default_pulse = (None, np.nan)
            elif sync_mode == cls.MODE_10:
                default_pulse = (np.nan, None)
            elif sync_mode == cls.MODE_11:
                default_pulse = (np.nan, np.nan)
            else:
                default_pulse = (None, None)

            sync_label = []
            sync_data = []
            try:
                label_size = f.attrs['label.size']
            except KeyError:
                warnings.warn('TimeAlignment file format has changed and it is not compatible. '
                              'You need to regenerate it. Please see PR#64 for more detail')
                # try to rescue
                for label in f["sync_data"]:
                    sync_label.append(label)
            else:
                for i in range(label_size):
                    sync_label.append(str(f.attrs[f'label.{i}']))

            g = f["sync_data"]
            for label in sync_label:
                sync_data.append(label)
                sync_data.append(np.array(g[label]))

            sync_pulse = {}
            g = f["sync_pulse"]
            for label in sync_label:
                try:
                    sync_pulse[label] = tuple(g[label])
                except KeyError:
                    sync_pulse[label] = default_pulse

            sync_valid = {}
            g = f["sync_valid"]
            for label in sync_label:
                try:
                    sync_valid[label] = np.array(g[label])
                except KeyError:
                    sync_valid[label] = None

            sync_align = {}
            g = f["sync_align"]
            for i in range(len(g) // 2):
                try:
                    key = tuple(g[f"{i}.key"])
                    dat = np.array(g[f"{i}.dat"])
                    if len(key) == 2:
                        sync_align[key] = dat
                except KeyError:
                    pass

        ret = TimeAlignment(
            *sync_data,
            mode=sync_mode,
            align_min_length=align_min_length,
            align_gap_threshold=align_gap_threshold,
            sync_pulse=sync_pulse,
            sync_valid=sync_valid,
        )

        ret._sync_align = sync_align
        return ret

    #

    @property
    def labels(self) -> Set[str]:
        """Listing labels.

        Returns
        -------
        set
            label names set

        """
        return set(self._sync_label)

    def rename_label(self, label: str, new_label: str):
        """Rename label.

        Parameters
        ----------
        label
            old label name
        new_label
            new label name

        Raises
        ------
        ValueError
            label not found or new_label has been used

        """
        try:
            self._index_of_label(new_label)
        except ValueError:
            # new_label hasn't been used
            pass
        else:
            raise ValueError(f"{new_label} has been used")

        index = self._index_of_label(label)
        self._sync_label[index] = new_label

    def get_sync_raw(self, label: str) -> np.ndarray:
        """Get the raw synchronize signal data which was not filtered by valid mask.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            synchronize signal data. (N, 2) matrix contains onset time and offset time.

        Raises
        ------
        ValueError
            mis-label

        """
        return self._sync_data[self._index_of_label(label)]

    def get_sync_clock_rate(self, label: str, kernel_size=100) -> np.ndarray:
        """Get clock rate of a recording system according to its constant interval pulse.

        Parameters
        ----------
        label
            data label.
        kernel_size
            kernel size of the median filter.

        Returns
        -------
        np.ndarray
            moving average of the clock rate of the recording system

        Raises
        ------
        ValueError
            mis-label
        RuntimeError
            Synchronize Pulse Mode does not support this mode (which does not have constant interval
            to detect the clock rate of the recording system).

        """
        data = self.get_sync_raw(label)
        if self.sync_mode in (self.MODE_00, self.MODE_01):
            data = np.diff(data[:, 0])
        elif self.sync_mode == self.MODE_10:
            data = data[:, 1] - data[:, 0]
        else:
            raise RuntimeError

        return median_filter(data, kernel_size, mode="wrap")

    def get_sync_pulse(self, label: str) -> Tuple[float, float]:
        """Get synchronize pulse information.

        It is method will try to calculate the interval value if any value is `None`.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        tuple
            onset interval and offset interval. NaN means it is randomize.

        Raises
        ------
        ValueError
            mis-label

        """
        index = self._index_of_label(label)
        pulse = self._sync_pulse[index]

        if pulse[0] is None or pulse[1] is None:
            self._sync_pulse[index] = pulse = self.calculate_sync_pulse(
                self._sync_data[index], pulse
            )
        return pulse

    @classmethod
    def calculate_sync_pulse(
        cls, sync: np.ndarray, pulse: Tuple[Optional[float], Optional[float]]
    ) -> Tuple[float, float]:
        """Try to calculate undetermined interval pulse value (`None`).

        Parameters
        ----------
        sync
            synchronize signal data.
        pulse
            pulse information

        Returns
        -------
        tuple
            pulse information

        """
        onset, offset = pulse

        if onset is None:
            onset = cls.calculate_sync_pulse_onset_interval(sync)

        if offset is None:
            offset = cls.calculate_sync_pulse_offset_interval(sync)

        return onset, offset

    @classmethod
    def calculate_sync_pulse_onset_interval(cls, sync: np.ndarray) -> float:
        """Calculate the median value of the onset pulse interval.

        Parameters
        ----------
        sync
            synchronize signal data.

        Returns
        -------
        float
            onset interval value

        """
        onset_int = np.diff(sync[:, 0])
        return float(np.median(onset_int))

    @classmethod
    def calculate_sync_pulse_offset_interval(cls, sync: np.ndarray) -> float:
        """Calculate the median value of the pulse width (duration between offset and onset).

        Parameters
        ----------
        sync
            synchronize signal data.

        Returns
        -------
        float
            pulse width

        """
        offset_int = sync[:, 1] - sync[:, 0]
        return float(np.median(offset_int))

    def get_valid_sync_mask(self, label: str) -> np.ndarray:
        """Get the valid pulse mask.

        This method will pick the pulse which its interval (onset) or pulse width (offset)
        within the 30%~70% of the distribution. For more detail. please see method `calculate_valid_sync_mask`.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            boolean array of valid pulse.

        Raises
        ------
        ValueError
            mis-label

        """
        index = self._index_of_label(label)
        valid = self._sync_valid[index]
        if valid is None:
            pulse = self.get_sync_pulse(label)
            self._sync_valid[index] = valid = self.calculate_valid_sync_mask(
                label, self._sync_data[index], pulse
            )

        return valid

    @classmethod
    def calculate_valid_sync_mask(
        cls, label: str, sync: np.ndarray, pulse: Tuple[float, float]
    ) -> np.ndarray:
        """Calculate the valid pulse mask for sync.

        This method will pick the pulse which its interval (onset)
        or pulse width (offset) within the 30%~70% with at-least 2 ms window of the distribution.

        Parameters
        ----------
        label
            synchronize signal data label. used for error message.
        sync
            synchronize signal data
        pulse
            synchronize pulse information.

        Returns
        -------
        np.ndarray
            boolean array of valid pulse.

        Raises
        ------
        ValueError
            value in synchronize pulse information not match to data distribution.

        """
        onset_int, offset_int = pulse

        if not np.isnan(onset_int):
            onset_int_diff = np.diff(sync[:, 0], prepend=sync[0, 0] - onset_int)
            t1, t2 = np.percentile(onset_int_diff, cls.INTERVAL_THRESHOLD)
            t1 = min(t1, onset_int - 0.01)
            t2 = max(t2, onset_int + 0.01)
            if not (t1 <= onset_int <= t2):
                raise ValueError(
                    f"{label} onset interval does not match to "
                    f"{cls.INTERVAL_THRESHOLD[0]}%~{cls.INTERVAL_THRESHOLD[1]}% "
                    f"boundary : {onset_int} not in ({t1}, {t2})"
                )

            onset_x = np.logical_and(t1 <= onset_int_diff, onset_int_diff <= t2)
        else:
            onset_x = np.ones((sync.shape[0],), dtype=bool)

        if not np.isnan(offset_int):
            offset_int_diff = sync[:, 1] - sync[:, 0]
            t1, t2 = np.percentile(offset_int_diff, cls.INTERVAL_THRESHOLD)
            t1 = min(t1, offset_int - 0.01)
            t2 = max(t2, offset_int + 0.01)
            if not (t1 <= offset_int <= t2):
                raise ValueError(
                    f"{label} offset interval does not match to "
                    f"{cls.INTERVAL_THRESHOLD[0]}%~{cls.INTERVAL_THRESHOLD[1]}% "
                    f"boundary : {onset_int} not in ({t1}, {t2})"
                )

            offset_x = np.logical_and(t1 <= offset_int_diff, offset_int_diff <= t2)
        else:
            offset_x = np.ones((sync.shape[0],), dtype=bool)

        return np.logical_and(onset_x, offset_x)

    def get_sync_valid(self, label: str) -> np.ndarray:
        """Get valid synchronize signal data.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            synchronize signal data.

        Raises
        ------
        ValueError
            mis-label

        """
        return self.get_sync_raw(label)[self.get_valid_sync_mask(label)]

    def get_sync_segment(self, label: str) -> np.ndarray:
        """Get valid time segment.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            time segment, a matrix which shape (N, 2) contains (time_start, time_end).

        Raises
        ------
        ValueError
            mis-label

        """
        sync = self.get_sync_raw(label)
        seg = self.get_sync_segment_index(label)

        return np.vstack((sync[seg[:, 0], 0], sync[seg[:, 1], 1])).T

    def get_sync_segment_index(self, label: str) -> np.ndarray:
        """Get valid index segment.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            index segment, a matrix which shape (N, 2) contains (index_start, index_end).

        Raises
        ------
        ValueError
            mis-label

        """
        valid = self.get_valid_sync_mask(label)
        seg_i = np.nonzero(valid)[0]

        if len(seg_i) == 0:
            return np.array([[0, len(valid)]])
        else:
            seg_ii = np.nonzero(np.diff(seg_i, prepend=seg_i[0]) != 1)[0]
            seg_ia = seg_i[seg_ii]
            seg_ib = np.roll(seg_i[seg_ii - 1], -1)

            return np.vstack((seg_ia, seg_ib)).T

    def get_sync_gap(self, label: str) -> np.ndarray:
        """Get invalid time gap.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            time gap, a matrix which shape (N, 2) contains (time_start, time_end).

        Raises
        ------
        ValueError
            mis-label

        """
        sync = self.get_sync_raw(label)
        gap = self.get_sync_gap_index(label)

        if len(gap) == 0:
            return np.zeros((0, 2), dtype=float)
        else:
            return np.vstack((sync[gap[:, 0], 0], sync[gap[:, 1], 1])).T

    def get_sync_gap_index(self, label: str) -> np.ndarray:
        """Get invalid index gap.

        Parameters
        ----------
        label
            data label.

        Returns
        -------
        np.ndarray
            index gap, a matrix which shape (N, 2) contains (index_start, index_end).

        Raises
        ------
        ValueError
            mis-label

        """
        valid = self.get_valid_sync_mask(label)
        gap_i = np.nonzero(~valid)[0]

        if len(gap_i) == 0:
            return np.zeros((0, 2))
        else:
            gap_ii = np.nonzero(np.diff(gap_i, prepend=gap_i[0]) != 1)[0]
            gap_ia = gap_i[gap_ii]
            gap_ib = np.roll(gap_i[gap_ii - 1], -1)

            return np.vstack((gap_ia, gap_ib)).T

    @overload
    def in_gap(self, label: str, t: float) -> bool:
        pass

    @overload
    def in_gap(self, label: str, t: np.ndarray) -> np.ndarray:
        pass

    def in_gap(self, label: str, t):
        """Determinate a time t is in the gap.

        Parameters
        ----------
        label
            data label.
        t
            time value or time array (any shape)

        Returns
        -------
        bool
            bool value or bool array (shape as same as t)

        Raises
        ------
        ValueError
            mis-label

        """
        g = self.get_sync_gap(label)

        if isinstance(t, np.ndarray):
            shape = t.shape
            x = t.flatten()
            x1 = g[:, 0][:, None] <= x[None, :]
            x2 = g[:, 1][:, None] <= x[None, :]
            x3 = np.vstack((x1, x2))
            x4 = np.sum(x3, axis=0) % 2 == 1
            return x4.reshape(shape)

        else:
            for t1, t2 in g:
                if t1 <= t < t2:
                    return True
            return False

    def sync_index_alignment(
        self, from_label: str, to_label: str, *, force: bool = False
    ) -> np.ndarray:
        """Get the index alignment result.

        This method will auto invoke `calculate_sync_index_alignment` when the result
        is not available yet.

        Returns
        -------
        np.ndarray
            a matrix with shape (N, 4) contains (start_from_index, start_to_index, stop_from_index, stop_to_index)

        Raises
        ------
        ValueError
            mis-label

        """
        if from_label == to_label:
            raise ValueError("same label")

        fi = self._index_of_label(from_label)
        ti = self._index_of_label(to_label)
        if fi < ti:
            ki = (fi, ti)
        else:
            ki = (ti, fi)
            from_label, to_label = to_label, from_label

        ia = self._sync_align.get(ki, None)

        if ia is None or force:
            self._sync_align[ki] = ia = self.calculate_sync_index_alignment(
                self.get_sync_valid(from_label),
                self.get_sync_valid(to_label),
                mode=self.sync_mode,
                threshold=self.align_gap_threshold,
                min_length=self.align_min_length,
            )

        if len(ia) == 0:
            return np.zeros((0, 4), dtype=int)

        if fi < ti:
            return ia
        else:
            # reorder column
            return ia[:, (1, 0, 3, 2)]

    def sync_time_alignment(self, from_label: str, to_label: str) -> np.ndarray:
        """Get the time alignment result.

        This method will auto invoke `calculate_sync_index_alignment` when the result
        is not available yet.

        Returns
        -------
        np.ndarray
            a matrix with shape (N, 4) contains (start_from_time, start_to_time, stop_from_time, stop_to_time)

        Raises
        ------
        ValueError
            mis-label

        """
        ref = self.get_sync_valid(from_label)
        obj = self.get_sync_valid(to_label)
        sia = self.sync_index_alignment(from_label, to_label)

        if len(sia) == 0:
            return np.zeros((0, 4), dtype=float)

        return np.vstack(
            (ref[sia[:, 0], 0], obj[sia[:, 1], 0], ref[sia[:, 2], 1], obj[sia[:, 3], 1])
        ).T

    @classmethod
    def calculate_sync_index_alignment(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        *,
        mode: str = MODE_10,
        threshold: float = 0.01,
        min_length: int = 10,
    ) -> np.ndarray:
        """Calculate the index alignment for two recording system.

        Parameters
        ----------
        a
            reference synchronize signal data
        b
            object synchronize signal data
        mode
            synchronize signal mode.
        threshold
            time difference threshold
        min_length
            at least aligned number

        Returns
        -------
        np.ndarray
            a matrix with shape (N, 4) contains (start_ref_index, start_obj_index, stop_ref_index, stop_obj_index)

        Raises
        ------
        NotImplementedError
            alignment for current mode is not supported yet.

        """

        if len(a) < min_length or len(b) < min_length:
            raise ValueError("sync data too short")

        if mode == cls.MODE_01:
            a = (a[:, 1] - a[:, 0])[:, None]
            b = (b[:, 1] - b[:, 0])[None, :]
            d = np.abs(a - b)
        elif mode in (cls.MODE_00, cls.MODE_10, cls.MODE_11):
            a = (np.diff(a[:, 0], prepend=a[0, 0]))[:, None]
            b = (np.diff(b[:, 0], prepend=b[0, 0]))[None, :]
            d = np.abs(a - b)
        else:
            raise NotImplementedError(
                f"calculate_sync_index_alignment for mode {mode} not implement yet"
            )

        result = cls._find_aligned_index(d, threshold, min_length)
        result = cls._keep_longest_index_alignment_result(result)
        result = cls._remove_outlier_index_alignment_result(result)

        return result

    @classmethod
    def _find_aligned_index(
        cls, d: np.ndarray, threshold: float, min_length: int
    ) -> np.ndarray:
        """Find aligned index segment.

        Parameters
        ----------
        d
            difference matrix
        threshold
            time difference threshold
        min_length
            at least aligned number

        Returns
        -------
        np.ndarray
            index align matrix

        """
        d = d < threshold
        nx, ny = d.shape
        xi, yi = np.nonzero(d)

        result = []
        for kx, ky in zip(xi, yi):
            if d[kx, ky]:
                n = 1

                # find beginning
                x1, y1 = kx, ky
                while x1 > 0 and y1 > 0 and d[x1 - 1, y1 - 1]:
                    x1 -= 1
                    y1 -= 1
                    n += 1
                    d[x1, y1] = False

                # find end
                x2, y2 = kx, ky
                while x2 < nx - 1 and y2 < ny - 1 and d[x2 + 1, y2 + 1]:
                    x2 += 1
                    y2 += 1
                    n += 1
                    d[x2, y2] = False

                if n >= min_length:
                    result.append((x1, y1, x2, y2))

                d[kx, ky] = False

        return np.array(result)

    @classmethod
    def _keep_longest_index_alignment_result(cls, result: np.ndarray) -> np.ndarray:
        """Keep the longest aligned index segments.

        and remove other short segment which are covered by larger one.

        Parameters
        ----------
        result
            index align matrix

        Returns
        -------
        np.ndarray
            index align matrix
        """

        ret = []

        for x1, y1, x2, y2 in result:
            add = True

            i = 0
            while i < len(ret):
                _x1, _y1, _x2, _y2 = ret[i]

                if x1 <= _x1 and _x2 <= x2 and y1 <= _y1 and _y2 <= y2:
                    del ret[i]
                elif _x1 <= x1 and x2 <= _x2 and _y1 <= y1 and y2 <= _y2:
                    add = False
                    i += 1
                else:
                    i += 1

            if add:
                ret.append((x1, y1, x2, y2))

        return np.array(ret)

    @classmethod
    def _remove_outlier_index_alignment_result(cls, result: np.ndarray) -> np.ndarray:
        """Remove the outlier aligned index segments, which do not close to the main aligned segments.

        Parameters
        ----------
        result
            index align matrix

        Returns
        -------
        np.ndarray
            index align matrix

        """
        if len(result) == 0:
            return result

        d = [0]

        x0, y0, s0 = None, None, None
        for x1, y1, x2, y2 in result:
            s1 = (y2 - y1) / (x2 - x1)

            if x0 is not None:
                dx = x2 - x0
                dy = dx * s0 + y0 - y2  # vertical distance between two line.
                d.append(dy / dx)

            x0, y0, s0 = x1, y1, s1

        d = np.array(d)
        d[0] = np.median(d)

        d0 = np.mean(d)
        d1 = np.std(d)
        dx = np.logical_and(d0 - 3 * d1 <= d, d <= d0 + 3 * d1)
        dx = np.logical_or(dx, np.roll(dx, -1))

        return result[dx]

    # time mapping function

    def avg_time_offset(self, label: str, to_label: str = missing) -> Tuple[float, float]:
        """Get the over all average time offset between two recording system.

        `time_offset = mean(T_to_label - T_from_label)`

        **Example**

        For N=2 recording systems time alignment

        >>> ta.avg_time_offset('B')
        >>> ta.avg_time_offset('A', 'B') # same

        for N>2 recording systems time alignment, always provide 2 lable's name

        >>> ta.avg_time_offset('A', 'C')
        >>> ta.avg_time_offset('B') # raise error

        Parameters
        ----------
        label
        to_label
            data label. default obj_label.

        Returns
        -------
        float
            average time offset
        float
            STD time offset.

        Raises
        ------
        ValueError
            mis-label or lost to_label for N>2 recording systems time alignment

        """

        if to_label is missing:
            label, to_label = self._switch_label(label)

        sia = self.sync_index_alignment(label, to_label)
        ref = self.get_sync_valid(label)
        obj = self.get_sync_valid(to_label)

        ret = []

        for x1, y1, x2, y2 in sia:
            a = ref[x1:x2, 0]
            b = obj[y1:y2, 0]
            ret.extend(list(b - a))

        ret = np.array(ret)

        return float(np.mean(ret)), float(np.std(ret))

    @overload
    def time_map(self, label: str, to_label: str = missing, *, interpolate_gap=False) -> "TimeMappingFunction":
        pass

    @overload
    def time_map(self, label: str, time: T, to_label: str = missing, *, interpolate_gap=False) -> T:
        pass

    def time_map(self, label: str, time=missing, to_label: str = missing, *, interpolate_gap=False):
        """Time mapping function.

        **Example**

        get time value from reference recording system to object recording system.

        >>> t_nyx = 1
        >>> t_npx = ta.time_map('npx', t_nyx)

        get mapping function which transform the time from reference recording system to object recording system.

        >>> t_nyx2npx = ta.time_map('npx')
        >>> t_npx = t_nyx2npx(t_nyx)

        for N>2 recording systems time alignment, always provide 2 lable's name

        >>> t_npx = ta.time_map('nyx', t_nyx, 'npx') # from nyx map to npx
        >>> t_nyx2npx = ta.time_map('nyx', 'npx')

        **Signature of the methods**

        * `time_map(B_label) -> fab`

          N=2 recording system case. return a function `(A_time) -> B_time`

        * `time_map(B_label, A_time) -> B_time`

          N=2 recording system case. return B_time

        * `time_map(A_label, B_label) -> fab`

          N>2 recording system case. return a function `(A_time) -> B_time`

        * `time_map(A_label, A_time, B_label) -> B_time`

          N>2 recording system case. return B_time

        **time type mapping**

        * `(int|float) -> float`
        * `(tuple|list|numpy.ndarray) -> numpy.ndarray`

          the shape of output as same as input's

        * `(Segment) -> Segment`

        Parameters
        ----------
        label
            from data label.
        time
            time value (float), sequence (array like), slice or a Seguemt.
        to_label
            to data label
        interpolate_gap
            interpolate the sync gap.

        Returns
        -------
        target_time
            if time given. return type as same as time, except array like return np.ndarray.
        function
            if time omitted. time mapping function.

        Raises
        ------
        ValueError
            mis-label, lost to_label for N>2 recording systems.
        """

        if time is missing and to_label is missing:
            label, to_label = self._switch_label(label)

        elif to_label is missing:
            if isinstance(time, str):
                time, to_label = missing, time
            else:
                label, to_label = self._switch_label(label)

        sta = self.sync_time_alignment(label, to_label)

        if interpolate_gap:
            t1 = (np.hstack((sta[:, 0], sta[:, 2]))).flatten()
            t2 = (np.hstack((sta[:, 1], sta[:, 3]))).flatten()
            f = [interp1d(t1, t2, bounds_error=False, fill_value='extrapolate')]
        else:
            f = [
                interp1d([x1, x2], [y1, y2], bounds_error=False, fill_value=np.nan)
                for x1, y1, x2, y2 in sta
            ]

        f = TimeMappingFunction(f)
        if time is missing:
            return f
        else:
            return f(time)


class TimeMappingFunction(Callable):
    """ Time/index mapping function. """

    __slots__ = ("__f",)

    def __init__(self, f):
        self.__f = f

    @overload
    def __call__(self, t: Union[int, float]) -> float:
        pass

    @overload
    def __call__(
        self, t: Union[Tuple[float, ...], List[float], np.ndarray]
    ) -> np.ndarray:
        pass

    @overload
    def __call__(self, t: Segment) -> Segment:
        pass

    def __call__(self, t):
        if isinstance(t, Segment):
            return Segment(self.__call__(t.asarray()))
        else:
            ret = np.full_like(t, np.nan, dtype=float)

            for f in self.__f:
                tmp = f(t)
                nan = np.isnan(tmp)
                ret[~nan] = tmp[~nan]

            if isinstance(t, (int, float)):
                return float(ret)
            else:
                return ret


class RepeatRandomSequenceGenerator:
    """Random Sequence Generator that is used in generate_example.

    The random sequence is stored and can be recall by calling reset().

    """

    def __init__(self, random: Callable[[], float]):
        self.index = 0
        self.value = []
        self.random = random

    def __call__(self):
        if self.index >= len(self.value):
            v = self.random()
            self.value.append(v)
            self.index += 1
            return v
        else:
            v = self.value[self.index]
            self.index += 1
            return v

    def reset(self):
        """Reset index."""
        self.index = 0
        return self

    def clear(self):
        """Reset sequence."""
        self.value.clear()
        return self


def generate_example(
    time_duration: float,
    sample_rate: int = 10,
    time_offset: Union[float, Callable[[], float]] = None,
    onset_interval: Union[float, Callable[[], float]] = 1.0,
    offset_interval: Union[float, Callable[[], float]] = 0.1,
    missing_rate: float = 0.0,
    noise_rate: float = 0.0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a synchronize signal data.

    **Kind of artifacts**

    1.  data missing

        When data missing happen, that whole section is missing. It happen when a recording
        does not store the machine clock information into store data, and we only get the
        time stamp value base on the number of row, which is not so reliable. The constant
        synchronize pulse interval may shorter than normal.

    2.  noise

        When a noise happen, it will introduce a short period pulse (pulse width equals to
        1/sample_rate) in the synchronize signal, and cause an additional synchronize signal
        onset and offset. The interval between the noise is short than normal.

    Parameters
    ----------
    time_duration
        total time duration.
    sample_rate
        data sample rate. for rounding the floating time value to create some jitter.
    time_offset
        global time offset. use a random value if omitted.
    onset_interval
        onset interval.
    offset_interval
        offset interval.
    missing_rate
        data message happen rate.
    noise_rate
        noise happen rate.

    Returns
    -------
    float
        time offset
    np.ndarray
        sync data [[onset, offset]]
    np.ndarray
        missing data [[time_stamp, time_gap]]
    np.ndarray
        noise data [[time_stamp, time_gap]]

    """
    if not (0 <= missing_rate < 1):
        raise ValueError(f"illegal missing_rate value : {missing_rate}")

    if not (0 <= noise_rate < 1):
        raise ValueError(f"illegal noise_rate value : {noise_rate}")

    if isinstance(onset_interval, (int, float)):
        onset_interval = lambda v=onset_interval: v
    elif not callable(onset_interval):
        raise TypeError

    if isinstance(offset_interval, (int, float)):
        offset_interval = lambda v=offset_interval: v
    elif not callable(offset_interval):
        raise TypeError

    if time_offset is None:
        time_offset = np.random.random()
    elif isinstance(time_offset, (int, float)):
        pass
    elif callable(time_offset):
        time_offset = time_offset()
    else:
        raise TypeError

    def _round(t):
        return round(t * sample_rate) / sample_rate

    dt = 1 / sample_rate

    ret_time = time_offset
    ret_sync = []
    ret_missing = []
    ret_noise = []

    while time_offset < time_duration:
        t1 = onset_interval()
        t2 = min(offset_interval(), t1)

        ret_sync.append((_round(time_offset), _round(time_offset + t2)))

        # only one unexpected thing happens, keep code simple
        if np.random.random() < noise_rate:
            # noise happened in a very short period,
            # so it change the value and go back at next sample

            # (t1 - dt) to make sure the time stamp is strictly increasing
            t = np.random.random() * (t1 - 2 * dt)

            if t + dt < t2:  # noise happen during onset time
                ret_sync[-1] = (_round(time_offset), _round(time_offset + t))
                ret_sync.append((_round(time_offset + t + dt), _round(time_offset + t2)))
                ret_noise.append((time_offset + t, dt))
            elif t2 < t:  # noise happen during offset time
                ret_sync.append((_round(time_offset + t), _round(time_offset + t + dt)))
                ret_noise.append((time_offset + t, dt))
            else:  # skip this case when t == t2
                pass

            time_offset += t1

        elif np.random.random() < missing_rate:
            # missing happened, the _onset time is shorter than normal
            t = np.random.random() * t1
            # make missing_gap smaller to keep following conditions simple
            g = np.random.random() * (t1 - t - dt)

            assert t + g < t1

            if 0 < t + g < t2:
                # happened during onset time
                ret_sync[-1] = (_round(time_offset), _round(time_offset + t2 - g))
            elif t < t2:
                # happened when offset happened
                ret_sync[-1] = (_round(time_offset), _round(time_offset + t))
            elif t2 < t:
                # happened during offset time
                pass
            else:
                # happened when onset happened
                # un-reachable
                assert False

            time_offset += t1 - g
            ret_missing.append((_round(time_offset + t), _round(g)))
        else:
            time_offset += t1

    return (
        ret_time,
        np.array(ret_sync),
        np.array(ret_missing).reshape((-1, 2)),
        np.array(ret_noise).reshape((-1, 2)),
    )


def plot_sync_pulse(
    sync: np.ndarray, y, is_gap=False, min_width: float = None, ax=None, **kwargs
):
    """Plot synchronize signal like data.

    use plt.broken_barh.

    Parameters
    ----------
    sync
        (N, 2) matrix contains (time_start, time_stop) or
        (time_start, time_duration) if is_gap is True.
    y
        plt.broken_barh(y)
    is_gap
    ax: matplotlib.axes.Axes
    kwargs
        plt.broken_barh(\*\*kwargs)

    """
    if ax is None:
        _, ax = plt.subplots()

    if not is_gap:
        sync = sync.copy()
        sync[:, 1] -= sync[:, 0]

    if min_width is not None:
        sync[sync[:, 1] < min_width, 1] = min_width

    ax.broken_barh(sync, y, lw=1, **kwargs)


def plot_time_alignment_result(
    ta: TimeAlignment,
    from_label: str,
    to_label: str,
    line_style: Dict[str, Any] = None,
    gap_style: Dict[str, Any] = None,
    ax=None,
):
    """Plot time alignment result.

    It plots a time aligned line which the points on the line are aligned time value.
    For example, a point (x, y) locate on the line, which mean the time value x in
    from_label align to the time value y in to_label.

    This plot also plot the gap lines indicate when the gap happened.

    Parameters
    ----------
    ta : TimeAlignment
    from_label
        x-axis data
    to_label
        y-axis data
    line_style
        plt.plot(\*\*line_style)
    gap_style
        plt.plot(\*\*line_style)
    ax : matplotlib.axes.Axes

    """
    if ax is None:
        _, ax = plt.subplots()

    default_line_style = dict(color="k")
    if line_style is not None:
        default_line_style.update(line_style)

    default_gap_style = dict(color="k", alpha=0.3)
    if gap_style is not None:
        default_gap_style.update(gap_style)

    f0 = np.min(ta.get_sync_raw(from_label))
    f1 = np.max(ta.get_sync_raw(from_label)) - f0
    t0 = np.min(ta.get_sync_raw(to_label))
    t1 = np.max(ta.get_sync_raw(to_label)) - t0

    for x1, y1, x2, y2 in ta.sync_time_alignment(from_label, to_label):
        ax.plot([x1, x2], [y1, y2], **default_line_style)
    ax.plot([np.nan], [np.nan], **default_line_style, label=f'{from_label}-{to_label}')

    g = ta.get_sync_gap(from_label)
    g[:, 1] -= g[:, 0]
    ax.broken_barh(g, (t0, t1), **default_gap_style)

    g = ta.get_sync_gap(to_label)
    g[:, 1] -= g[:, 0]
    for _g in g:
        ax.broken_barh([(f0, f1)], _g, **default_gap_style)

    ax.set_xlabel(from_label)
    ax.set_ylabel(to_label)


def plot_cross_correlation_result(
    ta: TimeAlignment, from_label: str, to_label: str
) -> np.ndarray:
    """Plot the cross correlation result for each validated segments.

     This method used in this function is the second candidate of
     time alignment methods. It may be re-picked someday.

    Parameters
    ----------
    ta : TimeAlignment
    from_label
    to_label

    """
    seg_a = ta.get_sync_segment_index(from_label)
    seg_b = ta.get_sync_segment_index(to_label)

    fig, axs = plt.subplots(len(seg_b), len(seg_a))

    a = ta.get_sync_raw(from_label)
    b = ta.get_sync_raw(to_label)

    ret = np.full((len(seg_a), len(seg_b)), np.nan)

    for i in range(len(seg_a)):
        for j in range(len(seg_b)):

            aa = a[slice(*seg_a[i])]
            bb = b[slice(*seg_b[j])]

            if len(aa) == 0 or len(bb) == 0:
                continue

            aa = aa[:, 1] - aa[:, 0]
            bb = bb[:, 1] - bb[:, 0]

            aa = (aa - np.mean(aa)) / np.std(aa)
            bb = (bb - np.mean(bb)) / np.std(bb)
            cc = np.correlate(aa, bb, mode="full") / min(len(aa), len(bb))

            xx = np.arange(len(aa) + len(bb) - 1) - len(bb)

            if len(seg_a) == 1 and len(seg_b) == 1:
                axs.plot(xx, cc)
            if len(seg_a) == 1:
                axs[j].plot(xx, cc)
            elif len(seg_b) == 1:
                axs[i].plot(xx, cc)
            else:
                axs[j, i].plot(xx, cc)

            k = np.argmax(cc) - len(bb)
            ret[i, j] = k

    return ret
