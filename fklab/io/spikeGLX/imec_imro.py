"""
=============================================
ImecImro (:mod:`fklab.io.spikeGLX.imec_imro`)
=============================================

Utilities for load, save, modify and plot imro (Imec Readout) file, which is used by SpikeGLX.

**Load/Save Imro**

load from file

>>> s = load_file('example.imro')
>>> s
ShankMap[4,2,640,384]

Above code show how to load a imro file. The numbers in the output of second line means
the map has 4-shanks, 2-columns, 640-rows and 384 channels.

read from meta file (SpikeGLX output file).

>>> s = load_file('output.imec.ap.meta')

>>> s[0, :, :]  # get all electrodes on shank 0
[Electrode[0,0,0],
 Electrode[0,1,0],
        :
 Electrode[0,0,9]]

>>> save_file('another.imro', s)    # save file

**Show Imro**

print text graph

>>> print_probe(s, print)

plot by Matplotlib.

>>> plot_probe(s, plot_electrode=True)

**Modify Imro**

Create a empty map

>>> s = ShankMap(24)    # 24 is probe type code for 4-shank Neuropixels version 2

add channels

>>> assign_channel_set(s, shank=0)

Or you can use pre-defined map pattern

>>> s = new_np24_imro_single_shank(0)

"""

import math
import random
import warnings
from collections import Counter
from pathlib import Path
from typing import List, Tuple, Sequence, IO, Union, overload, Optional, Callable, NamedTuple, Iterable
from typing_extensions import Literal

import numpy as np

__all__ = [
    # data class
    'ShankMap',
    'Electrode',
    'ProbeProfile',
    # constant
    'PROBE_TYPE',
    'REFERENCE_ELECTRODES',
    'CHANNEL_TYPES',
    # file IO
    'load_file',
    'load_shank_map',
    'load_imro',
    'load_channel_map',
    'save_file',
    'save_shank_map',
    'save_imro',
    'save_channel_map',
    'save_channelmap',
    'save_probe',
    # manipulate
    'assign_channel_clear',
    'assign_channel_random',
    'assign_channel_set',
    'new_np24_imro_single_shank',
    'new_np24_imro_stripe',
    'new_np24_imro_uniform',
    'new_np24_imro_shankN_highdensity',
    # other
    'reference_max_value',
    'reference_info',
    'channel_coordinate',
    'electrode_coordinate',
    # formatting and plotting
    'print_probe',
    'plot_probe',
    # error type
    'OutOfChannelMaxNumberError',
    'ChannelHasUsedError',
]


class ProbeProfile(NamedTuple):
    """Probe profile.

    Attributes
    ----------
    n_shank: int
        number of shank
    n_col_shank: int
        number of columns per shank
    n_row_shank: int
        number of rows per shank
    n_electrode_shank: int
        number of electrode per shank. It is equals to `n_col_shank * n_row_shank`.
    n_channels: int
        number of total channels.
    n_electrode_block: int
        number of electrode per block.

    References
    ----------
    https://github.com/open-ephys-plugins/neuropixels-pxi/blob/master/Source/Probes/Geometry.cpp#L27
    """
    n_shank: int
    n_col_shank: int
    n_row_shank: int
    n_electrode_shank: int
    n_channels: int
    n_electrode_block: int
    c_space: int  # electrodes column space, um
    r_space: int  # electrodes row space, um
    s_space: int  # shank space, um


# Profile of different version of neuropixels probe.

PROBE_TYPE_NP1 = ProbeProfile(1, 2, 480, 960, 384, 32, 32, 20, 0)
# PROBE_TYPE_NHP1 = ProbeProfile(1, 2, 64, 128, 128, 32)
# PROBE_TYPE_NHP2_10 = ProbeProfile(1, 2, 480, 960, 384, 32)
# PROBE_TYPE_NHP2_25 = ProbeProfile(1, 2, 1248, 2496, 384, 32)
# PROBE_TYPE_NHP2_45 = ProbeProfile(1, 2, 2208, 4416, 384, 32)
PROBE_TYPE_NP21 = ProbeProfile(1, 2, 640, 1280, 384, 48, 32, 15, 0)
PROBE_TYPE_NP24 = ProbeProfile(4, 2, 640, 1280, 384, 48, 32, 15, 250)
# PROBE_TYPE_UHD = ProbeProfile(1, 8, 48, 384, 384, 48)

PROBE_TYPE = {
    # probe_type: (n_shank, n_col_shank, n_row_shank)
    0: PROBE_TYPE_NP1,
    # 'NP1': PROBE_TYPE_NP1,
    # 'PRB_1_4_0480_1': PROBE_TYPE_NP1,
    # 'PRB_1_4_0480_1_C': PROBE_TYPE_NP1,
    # 'PRB_1_2_0480_2': PROBE_TYPE_NP1,
    # 'NHP1': PROBE_TYPE_NHP1,
    # 'NP1200': PROBE_TYPE_NHP1,
    # 'NP1210': PROBE_TYPE_NHP1,
    # 'NHP10': PROBE_TYPE_NHP2_10,
    # 'NP1010': PROBE_TYPE_NHP2_10,
    # 'NHP25': PROBE_TYPE_NHP2_25,
    # 'NP1020': PROBE_TYPE_NHP2_25,
    # 'NP1021': PROBE_TYPE_NHP2_25,
    # 'NHP45': PROBE_TYPE_NHP2_45,
    # 'NP1030': PROBE_TYPE_NHP2_45,
    # 'NP1031': PROBE_TYPE_NHP2_45,
    # 'UHD1': PROBE_TYPE_UHD,
    # 'NP1100': PROBE_TYPE_UHD,
    # 'UHD2': PROBE_TYPE_UHD,
    # 'NP1110': PROBE_TYPE_UHD,
    21: PROBE_TYPE_NP21,
    'NP2_1': PROBE_TYPE_NP21,
    'PRB2_1_2_0640_0': PROBE_TYPE_NP21,
    'PRB2_1_4_0480_1': PROBE_TYPE_NP21,
    'NP2000': PROBE_TYPE_NP21,
    24: PROBE_TYPE_NP24,
    'NP2_4': PROBE_TYPE_NP24,
    'PRB2_4_2_0640_0': PROBE_TYPE_NP24,
    # 'NP2010': PROBE_TYPE_NP24,
}
"""mapping version code/string to profile"""

REFERENCE_ELECTRODES = {
    0: (192, 576, 960),
    21: (127, 507, 887, 1251),
    24: (127, 511, 895, 1279)
}
"""reference channels of different version of neuropixels"""

CHANNEL_TYPES = {
    # TODO add type 0, 21
    24: (('AP', 'LF', 'SY'), (384, 0, 1))
}
"""number of channel type. used by channel map."""

_ITER = Union[None, int, slice, range, Sequence[int]]


def _in(i: _ITER) -> Callable[[int], bool]:
    """
    1.  all

        >>> f = _in(None)
        >>> f(0)
        True

    2.  exact number

        >>> _in(1)
        >>> _in([0, 1, 2])

    3.  in a range

        >>> _in(slice(0, 10, 2))
        >>> _in(range(0, 10, 2))

    Parameters
    ----------
    i

    Returns
    -------
    callable
        with signature `(x: int) -> bool`. Does x in i?
    """
    if i is None:
        return lambda it: True
    elif isinstance(i, int):
        return lambda it: it == i
    elif isinstance(i, slice):
        if i.start is None and i.stop is None:
            return lambda it: True
        elif i.start is not None and i.stop is not None:
            return lambda it: i.start <= it < i.stop
        elif i.start is not None:
            return lambda it: i.start <= it
        else:
            return lambda it: it < i.stop
    elif isinstance(i, range):
        i = tuple(i)
        return lambda it: it in i
    elif isinstance(i, (tuple, list)):
        return lambda it: it in i
    else:
        raise TypeError()


def _iter(t: _ITER, m: int) -> Sequence[int]:
    """
    1.  all

        >>> _iter(None, 10)
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    2.  iterating sequence

        >>> _iter(1, 10)
        (1,)
        >>> _iter([0, 1, 2], 10)
        (0, 1, 2)

    3.  iterating a range

        >>> _iter(range(3), 10)
        (0, 1, 2)
        >>> _iter(slice(None, None), 10)
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    value out of range (`not (0 <= t < m)`) will be dropped.

    Parameters
    ----------
    t
    m
        max value

    Returns
    -------
    tuple

    """
    if t is None:
        return tuple(range(m))

    def _filter(i):
        return 0 <= i < m

    if isinstance(t, int):
        if _filter(t):
            return t,
        else:
            return tuple()
    elif isinstance(t, tuple):
        return tuple(filter(_filter, t))
    elif isinstance(t, list):
        return tuple(filter(_filter, t))
    elif isinstance(t, range):
        return tuple(filter(_filter, t))
    elif isinstance(t, slice):
        t0 = t.start if t.start is not None else 0
        t1 = t.stop if t.stop is not None else m
        t2 = t.step if t.step is not None else 1
        return tuple(filter(_filter, range(t0, t1, t2)))
    else:
        raise TypeError()


class Electrode:
    """
    Electrode.

    Electrodes with same shank, column and row are the same electrodes.

    Attributes
    ----------
    shank
        on which shank. start counting from left.
    column
        at which column. start counting from left.
    row
        at which row. start counting from tip.
    electrode
        electrode number.
    in_used
        is used? Otherwise, it could be a bad channel(electrode).
    sort_index
        display index on SpikeGLX
    ap_band_gain
        attribute on NP1
    lf_band_gain
        attribute on NP1
    ap_hp_filter
        attribute on NP1
    """
    electrode: int
    sort_index: int
    ap_band_gain: int
    lf_band_gain: int
    ap_hp_filter: bool

    def __init__(self, shank: int, column: int, row: int, in_used: Union[bool, int] = True):
        self._shank = shank
        self._column = column
        self._row = row

        if isinstance(in_used, int):
            in_used = in_used != 0

        self.in_used = in_used

    @property
    def shank(self) -> int:
        """on which shank. start counting from left."""
        return self._shank

    @property
    def column(self) -> int:
        """at which column. start counting from left."""
        return self._column

    @property
    def row(self) -> int:
        """at which row. start counting from tip."""
        return self._row

    def __str__(self):
        return f'Electrode[{self.shank},{self.column},{self.row}]'

    def __repr__(self):
        return f'Electrode[{self.shank},{self.column},{self.row}]'

    def __eq__(self, other):
        try:
            return self._shank == other.shank and \
                self._column == other.column and \
                self._row == other.row
        except AttributeError:
            return False

    def __hash__(self):
        return hash((self._shank, self._column, self._row))

    def __lt__(self, other):
        return (self.shank, self.row, self.column) < (other.shank, other.row, other.column)


class ShankMap:
    """
    Abstract shank map, imro (Imec readout).

    Attributes
    ----------
    type
        probe type code.
    electrodes
        list of electrodes. sorted in channel ordering.
    n_shank
    n_col_shank
    n_row_shank
    n_electrode_shank
    n_channels
    n_electrode_block
    reference
        reference type. see `reference_info` for more information.
    reference_info
        reference information. see `reference_info` for more information.
    channel_count
        number of channel type. used by channel map.

    """

    def __init__(self, probe_type: int, electrodes: List[Electrode] = None):
        """
        Create a shank map.

        Parameters
        ----------
        probe_type
            probe type code.
        electrodes
            list of electrodes.

        Raises
        ------
        OutOfChannelMaxNumberError
            number of electrodes over limit
        ChannelHasUsedError
            duplicated channels using in electrodes
        """
        if electrodes is None:
            electrodes = []
        else:
            OutOfChannelMaxNumberError.raise_if_over(probe_type, electrodes)
            ChannelHasUsedError.raise_if_duplicated(electrodes)

            for i, e in enumerate(electrodes):
                e.sort_index = i

        self.probe_type = probe_type
        self._electrodes = electrodes
        self._reference = 0
        self._sort_index = len(electrodes)
        self._modify_count = 0
        if len(electrodes):
            self._set_electrode()
            self.sort_electrode()

    @property
    def probe_profile(self) -> ProbeProfile:
        return PROBE_TYPE[self.probe_type]

    @property
    def n_shank(self) -> int:
        return PROBE_TYPE[self.probe_type].n_shank

    @property
    def n_col_shank(self) -> int:
        return PROBE_TYPE[self.probe_type].n_col_shank

    @property
    def n_row_shank(self) -> int:
        return PROBE_TYPE[self.probe_type].n_row_shank

    @property
    def n_electrode_shank(self) -> int:
        return PROBE_TYPE[self.probe_type].n_electrode_shank

    @property
    def n_channels(self) -> int:
        return PROBE_TYPE[self.probe_type].n_channels

    @property
    def n_electrode_block(self) -> int:
        return PROBE_TYPE[self.probe_type].n_electrode_block

    @property
    def reference(self) -> int:
        """reference type. see `reference_info` for more information."""
        return self._reference

    @reference.setter
    def reference(self, value: int):
        if not (0 <= value < reference_max_value(self.probe_type)):
            raise ValueError(f'illegal reference value : {value}')

        self._reference = value

    @property
    def reference_info(self) -> Tuple[str, int, int]:
        """
        reference information. see `reference_info` for more information.

        Returns
        -------
        reference_type: {'ext', 'tip', 'on-shank'}
            ext: external
            tip
        reference_shank: int
            0 if reference_type is 'ext'
        reference_channel:int
            0 if reference_type is 'ext' or 'tip'

        """
        return reference_info(self.probe_type, self._reference)

    @property
    def channel_count(self) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
        return CHANNEL_TYPES[self.probe_type]

    @property
    def electrodes(self) -> List[Electrode]:
        if self._modify_count > 0:
            self.sort_electrode()
        return self._electrodes

    @property
    def channel_shank(self) -> np.ndarray:
        return np.array([it.shank for it in self.electrodes])

    @property
    def channel_pos_x(self) -> np.ndarray:
        x, y = channel_coordinate(self)
        return x

    @property
    def channel_pos_y(self) -> np.ndarray:
        x, y = channel_coordinate(self)
        return y

    def __str__(self):
        return f'ShankMap[{self.n_shank},{self.n_col_shank},{self.n_row_shank},{len(self._electrodes)}]'

    __repr__ = __str__

    def __len__(self):
        return len(self._electrodes)

    def __getitem__(self, item):
        """
        Get electrodes.

        Parameters
        ----------
        item: int or tuple of 3 int or tuple of _ITER.

        Returns
        -------
        electrodes: Electrode or list of Electrode

        """
        if isinstance(item, tuple):
            s, c, r = item
            if isinstance(s, int) and isinstance(c, int) and isinstance(r, int):
                for ch in self.electrodes:
                    if ch.shank == s and ch.column == c and ch.row == r:
                        return ch
                return None
            else:
                s = _in(s)
                c = _in(c)
                r = _in(r)
                _s = lambda it: s(it.shank)
                _c = lambda it: c(it.column)
                _r = lambda it: r(it.row)
                return list(filter(_r, filter(_c, filter(_s, self.electrodes))))
        else:
            return self.electrodes[item]

    def __delitem__(self, item):
        """
        remove electrodes.

        Parameters
        ----------
        item

        See Also
        --------
        ShankMap.del_electrode

        """
        if isinstance(item, tuple):
            self.del_electrode(*item)
        else:
            del self.electrodes[item]

    def add_electrode(self, shank: int, column: int, row: int,
                      in_used: bool = True,
                      exist_ok: Optional[bool] = False) -> Optional[Electrode]:
        """
        Add an electrode into this map.

        Parameters
        ----------
        shank
            which shank
        column
            which column
        row
            which row
        in_used
            Is it used.
        exist_ok
            `exist_ok == False` will raise an error if electrode has existed.
            `exist_ok == None` will return None if electrode has existed.

        Returns
        -------
        Electrode
            return an electrode which has been created.

        Raises
        ------
        ValueError
            one of shank, column and row out of range
        OutOfChannelMaxNumberError
            this map has max number of channels, and cannot add anymore
        ChannelHasUsedError
            duplicated channels using in electrodes

        """
        probe_type = PROBE_TYPE[self.probe_type]

        if not (0 <= shank < probe_type.n_shank):
            raise ValueError(f'shank value out of range : {shank}')

        if not (0 <= column < probe_type.n_col_shank):
            raise ValueError(f'column value out of range : {column}')

        if not (0 <= row < probe_type.n_row_shank):
            raise ValueError(f'row value out of range : {row}')

        e = self[shank, column, row]

        if e is None:
            OutOfChannelMaxNumberError.raise_if_over(self.probe_type, len(self._electrodes) + 1)

            e = Electrode(shank, column, row, in_used)
            ChannelHasUsedError.raise_if_duplicated(self, e)

            e_ref = _e2c(self.probe_type, e.shank, e)[1]

            e.reference = self._reference
            e.electrode = _p2e(self.probe_type, e)
            e.sort_index = self._sort_index
            self._electrodes.append(e)
            self._sort_index += 1
            self._modify_count += 1
            return e
        elif exist_ok is None:
            return None
        elif exist_ok:
            return e
        else:
            raise ChannelHasUsedError(f'electrode Used : {e}')

    @overload
    def del_electrode(self, shank: int, column: int, row: int) -> Optional[Electrode]:
        pass

    @overload
    def del_electrode(self, shank: _ITER, column: _ITER, row: _ITER) -> List[Electrode]:
        pass

    def del_electrode(self, shank, column, row):
        """
        remove electrodes from this map.

        Parameters
        ----------
        shank
            which shank. type could be None (remove all), int, sequence of int, range and slice.
        column
            which column. possible as same as shank
        row
            which row. possible as same as shank

        Returns
        -------
        electrodes: electrode or list of Electrode
            removed electrodes

        """
        electrodes = self.electrodes
        if isinstance(shank, int) and isinstance(column, int) and isinstance(row, int):
            for i, ch in enumerate(electrodes):
                if ch.shank == shank and ch.column == column and ch.row == row:
                    break
            else:
                return None

            e = electrodes[i]
            del electrodes[i]
            self._modify_count += 1
            return e

        else:
            in_shank = _in(shank)
            in_column = _in(column)
            in_row = _in(row)

            ret = []
            rem = []
            for ch in electrodes:
                if in_shank(ch.shank) and in_column(ch.column) and in_row(ch.row):
                    ret.append(ch)
                else:
                    rem.append(ch)

            electrodes.clear()
            electrodes.extend(rem)
            self._modify_count += 1
            return ret

    def _set_electrode(self):
        """reassign electrode number to all electrodes"""
        for e in self._electrodes:
            e.electrode = _p2e(self.probe_type, e)

    def sort_electrode(self):
        """sorting electrode according to its channel number"""
        self._electrodes.sort(key=lambda it: _e2c(self.probe_type, it.shank, it)[1])
        self._modify_count = 0

    def apply_sort_index(self, file: Union[str, Path, np.ndarray]):
        """
        set `Electrode.sort_index` according to channelmap file (`.imec.cmp`).

        Parameters
        ----------
        file
            file path.

        """
        if isinstance(file, str):
            file = Path(file)

        if isinstance(file, Path):
            if file.suffixes == ['.imec', '.cmp']:
                count, acq_index, sort_index = load_file(file)
            else:
                raise RuntimeError('not a channel map (.imec.cmp) file')

            if self.channel_count[1] != count:
                raise RuntimeError(f'channel count mismatch : {self.channel_count} != {count}')
        else:
            sort_index = file

        count_name, count = self.channel_count

        try:
            sy = count[count_name.index("SY")]
        except ValueError:
            sy = 0

        electrodes = self.electrodes
        total = sum(count)
        if len(electrodes) + sy != total:
            raise RuntimeError(f"channel count mismatch : ({len(electrodes)},0,{sy}) != {count}")

        for i in range(total - sy):
            electrodes[i].sort_index = sort_index[i]

        self._sort_index = total - sy

    def channel_sort_index(self, sy: int = 1) -> np.ndarray:
        """

        Parameters
        ----------
        sy
            sync channel count

        Returns
        -------
        numpy.ndarray
            a array contains `Electrode.sort_index`

        """
        size = len(self.electrodes)
        if self._sort_index != size:
            ls = list(self.electrodes)
            ls.sort(lambda it: it.sort_index)
            for i, e in enumerate(ls):
                e.sort_index = i

        ret = np.zeros((size + sy,), dtype=int)
        for i, e in enumerate(self.electrodes):
            ret[i] = e.sort_index

        for i in range(sy):
            ret[size + i] = size + i

        return ret

    def __eq__(self, other):
        if not isinstance(other, ShankMap):
            return False

        if self.probe_type != other.probe_type:
            return False

        if len(self._electrodes) != len(other._electrodes):
            return False

        for a, b in zip(self.electrodes, other.electrodes):
            if a != b:
                return False

        return True


class OutOfChannelMaxNumberError(RuntimeError):
    """Error of a map which has too many channels that over its limitation."""

    def __init__(self, number: int, total: int):
        super().__init__(f'channel count {number} out of max limitation {total}')

    @classmethod
    def raise_if_over(cls, type_code: int, channel: Union[int, List[Electrode]]):
        total = PROBE_TYPE[type_code].n_channels
        if not isinstance(channel, int):
            channel = len(channel)

        if channel > total:
            raise OutOfChannelMaxNumberError(channel, total)


class ChannelHasUsedError(RuntimeError):
    """Error of a map contains two electrodes with same channel.

    This limitation came from 4-shank Neuropixels version 2.
    """

    @classmethod
    def get_duplicated(cls, e: Union[ShankMap, List[Electrode]]) -> List[int]:
        """Get duplicated channels."""
        if isinstance(e, ShankMap):
            e = e.electrodes

        c = Counter()
        for it in e:
            bank, channel = _e2c24(it.shank, it)
            c[channel] += 1

        return [ch for ch, v in c.items() if v > 1]

    @classmethod
    def test_unique(cls, e: Union[ShankMap, List[Electrode]]) -> bool:
        """Does `e` do not contain duplicated channels."""
        return len(cls.get_duplicated(e)) == 0

    @classmethod
    def test_duplicated(cls, shank_map: Union[ShankMap, List[Electrode]], e: Electrode) -> bool:
        """Does e is able to be add into shank_map"""
        if isinstance(shank_map, ShankMap):
            es = shank_map.electrodes
        else:
            es = shank_map

        bank, channel = _e2c24(e.shank, e)
        for it in es:
            _bank, _channel = _e2c24(it.shank, it)
            if channel == _channel:
                return False
        return True

    @classmethod
    def raise_if_duplicated(cls, m: Union[ShankMap, List[Electrode]], e: Electrode = None):
        """
        Raise ChannelHasUsedError if `m` contains duplicated channels (when `e` is None) or
        `e` is duplicated in `m`.

        Parameters
        ----------
        m
            shank map or list of Electrode
        e : Electrode
            an Electrode need to be added into m

        Returns
        -------

        """
        if e is None:
            channels = cls.get_duplicated(m)
            if len(channels) > 0:
                raise ChannelHasUsedError(f'channel duplicated : {channels}')
        else:
            if not cls.test_duplicated(m, e):
                raise ChannelHasUsedError(f'channel duplicated : {e}')


def reference_max_value(type_code: int) -> int:
    """get max possible value for probe type."""
    n_shank = PROBE_TYPE[type_code].n_shank
    refs = REFERENCE_ELECTRODES[type_code]
    return 1 + n_shank + n_shank * len(refs)


def reference_info(type_code: int, reference: int) -> Tuple[str, int, int]:
    """
    get information of reference value.

    Parameters
    ----------
    type_code: int
        probe type code.
    reference: int
        reference number

    Returns
    -------
    reference_type: {'ext', 'tip', 'on-shank'}
        ext: external
        tip
    reference_shank: int
        0 if reference_type is 'ext'
    reference_channel:int
        0 if reference_type is 'ext' or 'tip'

    """
    if reference == 0:
        return 'ext', 0, 0

    n_shank = PROBE_TYPE[type_code].n_shank
    ref_shank = REFERENCE_ELECTRODES[type_code]

    if reference < n_shank + 1:
        return 'tip', reference - n_shank, 0

    x = reference - n_shank - 1
    s = x // len(ref_shank)
    c = ref_shank[x % len(ref_shank)]
    return 'on-shank', s, c


# data array for electrode-channel mapping

ELECTRODE_MAP_21 = np.array([
    [1, 7, 5, 3],
    [0, 4, 8, 12]
])

ELECTRODE_MAP_24 = np.array([
    [0, 2, 4, 6, 5, 7, 1, 3],  # shank-0
    [1, 3, 5, 7, 4, 6, 0, 2],  # shank-1
    [4, 6, 0, 2, 1, 3, 5, 7],  # shank-2
    [5, 7, 1, 3, 0, 2, 4, 6],  # shank-3
])


def _p2e(_type: int, e):
    """
    position to electrode

    Parameters
    ----------
    _type
        probe type code
    e : Electrode or tuple of (col, row) or tuple of array.
        Electrode, or electrode position (col, row).

    Returns
    -------
    electrode: int or np.ndarray
        electrode number

    """
    n_col = PROBE_TYPE[_type].n_col_shank
    if isinstance(e, Electrode):
        r = e.row
        c = e.column
    else:
        c, r = e

    return r * n_col + c


def _e2p(_type: int, e):
    """
    electrode number or position.

    Parameters
    ----------
    _type
        probe type code
    e : int or np.ndarray
        electrode number

    Returns
    -------
    column: int or np.ndarray
    row: int or np.ndarray

    """
    n_col = PROBE_TYPE[_type].n_col_shank
    r = e // n_col
    c = e % n_col

    return c, r


def _e2c(_type: int, shank, electrode):
    """
    electrode to channel.

    Parameters
    ----------
    _type
        probe type code
    shank : int or np.ndarray
        shank number
    electrode : int or np.ndarray or Electrode
        electrode number

    Returns
    -------
    bank
        bank number
    channel
        channel number

    """
    if _type == 0:
        return _e2c0(electrode)
    elif _type == 21:
        return _e2c21(electrode)
    elif _type == 24:
        return _e2c24(shank, electrode)
    else:
        raise ValueError(f'unsupported probe type : {_type}')


def _e2c0(electrode):
    """

    Parameters
    ----------
    electrode : int or np.ndarray or Electrode

    Returns
    -------
    bank
        bank number
    channel
        channel number

    """
    # TODO not tested
    if isinstance(electrode, Electrode):
        electrode = _p2e(0, electrode)
    bank = electrode // 384
    channel = electrode % 384
    return bank, channel


def _e2c21(electrode):
    """
    electrode to channel for NP21.

    Parameters
    ----------
    electrode : int or np.ndarray or Electrode

    Returns
    -------
    bank
        bank number
    channel
        channel number

    """
    # TODO not tested

    if isinstance(electrode, Electrode):
        electrode = _p2e(24, electrode)
    bf, ba = ELECTRODE_MAP_21
    br = electrode % 2
    bank = electrode // 384
    electrode -= bank * 384
    block = electrode // 32
    index = electrode % 32
    row = index // 2
    return bank, 2 * ((row * bf[bank] + br * ba[bank]) % 16) + 32 * block + br


def _e2c24(shank, electrode):
    """
    electrode to channel for NP24.

    Parameters
    ----------
    shank : int or np.ndarray
    electrode : int or np.ndarray or Electrode

    Returns
    -------
    bank
        bank number
    channel
        channel number

    References
    ----------
    https://github.com/open-ephys-plugins/neuropixels-pxi/blob/master/Source/Probes/Geometry.cpp#L271

    """
    if isinstance(electrode, Electrode):
        electrode = _p2e(24, electrode)

    bank = electrode // 384
    electrode = electrode % 384
    block = electrode // 48
    block = ELECTRODE_MAP_24[shank, block]
    index = electrode % 48
    return bank, 48 * block + index


def _c2e(_type: int, shank, bank, channel):
    """
    channel to electrode

    Parameters
    ----------
    _type
        probe type code
    shank
        shank number. This parameter can be a np.ndarray when channel is a np.ndarray.
        Only used by NP24, ignored by other probe type.
    bank
        bank number. This parameter can be a np.ndarray when channel is a np.ndarray
    channel
        channel number. Not all of the three arguments need to be the same type.

    Returns
    -------
    electrode:int

    """
    if _type == 0:
        return _c2e0(bank, channel)
    elif _type == 21:
        return _c2e21(bank, channel)
    elif _type == 24:
        return _c2e24(shank, bank, channel)
    else:
        raise ValueError(f'unsupported probe type : {_type}')


def _c2e0(bank, channel):
    """
    channel to electrode for NP1.

    Parameters
    ----------
    bank
        bank number. This parameter can be a np.ndarray when channel is a np.ndarray
    channel
        channel number. Not all of the three arguments need to be the same type.

    Returns
    -------
    electrode: int or np.ndarray
        electrode number return np.ndarray when channel is a np.ndarray

    """
    # TODO not tested
    return bank * 384 + channel


def _c2e21(bank, channel):
    """
    channel to electrode for NP21.

    Parameters
    ----------
    bank
        bank number. This parameter can be a np.ndarray when channel is a np.ndarray
    channel
        channel number. Not all of the three arguments need to be the same type.

    Returns
    -------
    electrode: int or np.ndarray
        electrode number return np.ndarray when channel is a np.ndarray
    """
    # TODO not tested
    if isinstance(bank, np.ndarray):
        neg = bank < 0
        bank[neg] = channel[neg] // 384
    elif bank < 0:
        bank = channel // 384

    bf, ba = ELECTRODE_MAP_21
    channel = channel % 384

    br = channel % 2
    block = channel // 32
    rem = (channel % 32 - br) // 2
    possible = np.arange(0, 15)

    if isinstance(channel, np.ndarray):
        if isinstance(bank, np.ndarray):
            if channel.ndim != 1:
                raise ValueError('dimension of channel not 1')
            if channel.shape != bank.shape:
                raise ValueError('shape of channel and bank not same')
            possible = (possible[None, :] * bf[bank, None] + (br * ba[bank])[:, None]) % 16
            # shape (channel, 15)
        else:
            possible = (possible * bf[bank] + (br * ba[bank])[:, None]) % 16
            # shape (channel, 15)
        row = np.nonzero(possible == rem[:, None])[1]
    elif isinstance(bank, np.ndarray):
        raise TypeError('bank cannot be a array if channel is an int')
    else:
        possible = (possible * bf[bank] + br * ba[bank]) % 16
        row = np.nonzero(possible == rem)[0][0]

    return bank * 384 + block * 32 + row * 2 + br


def _c2e24(shank, bank, channel):
    """
    channel to electrode for NP24.

    Parameters
    ----------
    shank: int or np.ndarray
        shank number. This parameter can be a np.ndarray when channel is a np.ndarray
    bank: int or np.ndarray
        bank number. This parameter can be a np.ndarray when channel is a np.ndarray
    channel: int or np.ndarray
        channel number. Not all of the three arguments need to be the same type.

    Returns
    -------
    electrode: int or np.ndarray
        electrode number return np.ndarray when channel is a np.ndarray

    """
    if isinstance(bank, np.ndarray):
        neg = bank < 0
        bank[neg] = channel[neg] // 384
    elif bank < 0:
        bank = channel // 384

    channel = channel % 384
    index = channel % 48
    block = channel // 48

    x = None
    if isinstance(shank, np.ndarray) and isinstance(block, np.ndarray):
        x, block = np.nonzero(ELECTRODE_MAP_24[shank] == block[:, None])
    elif isinstance(block, np.ndarray):
        shank = int(shank)
        x, block = np.nonzero(ELECTRODE_MAP_24[shank][None, :] == block[:, None])
    else:
        block = np.nonzero(ELECTRODE_MAP_24[shank] == block)
        if not isinstance(shank, np.ndarray):
            block = block[0]

    if isinstance(channel, np.ndarray) and len(x) != len(channel):
        raise RuntimeError()

    return 384 * bank + 48 * block + index


def _endswith(a: List[str], b: List[str]) -> bool:
    """List version endswith."""
    if len(b) == 0:
        return True
    elif len(a) == len(b):
        return a == b
    elif len(a) < len(b):
        return False

    return a[-len(b):] == b


def load_file(file: Union[str, Path]):
    """
    load file. This function use file extension name to identify file kinds.

    Allows:
    * imro (`.imro`)
    * shank map (`.imec.smp`)
    * channel map (`.imec.cmp`)
    * SpikeGLX meta (`.ap.meta`, `.lf.meta`)

    Parameters
    ----------
    file
        file path.

    Returns
    -------
    object
        return type depends on the file type. Except channel map file (`.imec.cmp`),
        others file type return :class:`ShankMap` type.

    See Also
    --------
    load_channel_map
    load_shank_map
    load_imro

    """
    if isinstance(file, str):
        file = Path(file)

    if _endswith(file.suffixes, ['.imec', '.smp']):
        with file.open() as f:
            return load_shank_map(f)
    elif _endswith(file.suffixes, ['.imec', '.cmp']):
        with file.open() as f:
            return load_channel_map(f)
    elif _endswith(file.suffixes, ['.imro']):
        with file.open() as f:
            return load_imro(''.join(map(str.strip, f.readlines())))
    elif _endswith(file.suffixes, ['.ap', '.meta']) or _endswith(file.suffixes, ['.lf', '.meta']):
        from fklab.io.spikeGLX import readMeta
        return load_imro(readMeta(file)['imroTbl'])
    else:
        raise ValueError(f'cannot infer file type from file suffix : {file.suffixes}')


def load_channel_map(source) -> Tuple[Tuple[int, ...], np.ndarray, np.ndarray]:
    """
    load channel map file (`.imec.cmp`).

    Parameters
    ----------
    source : str or list of str or IO
        file content (str or list of str) or file stream.

    Returns
    -------
    channel count : tuple of int
    acq_index : str array
    sort_index : int array

    """
    if isinstance(source, str):
        source = source.split('\n')

    count = tuple()
    acq_index = []
    sort_index = []
    i = 0

    for line in source:
        line = line.strip()

        if i == 0:  # first line
            part = line.split(',')
            count = tuple(map(int, part))
            i += 1
        else:
            name, index = tuple(map(int, line.split(' ')))
            acq_index.append(name)
            sort_index.append(index)

    return count, np.array(acq_index), np.array(sort_index)


def load_shank_map(source) -> ShankMap:
    """
    load shank map file (`.imec.smp`)

    Parameters
    ----------
    source : str or list of str or IO
        file content (str or list of str) or file stream.

    Returns
    -------
    ShankMap

    """
    if isinstance(source, str):
        source = source.split('\n')

    p_type = 21
    electrodes = []
    i = 0

    for line in source:
        line = line.strip()

        if i == 0:  # first line
            part = line.split(',')
            n_shank, n_col_shank, n_row_shank = tuple(map(int, part))
            if n_shank == 4:
                p_type = 24
            i += 1

        else:
            part = line.split(' ')
            s, c, r, u = tuple(map(int, part))
            electrodes.append(Electrode(s, c, r, u))

    return ShankMap(p_type, electrodes)


def load_imro(source) -> ShankMap:
    """
    load imro file (`.imrc`, imec readout).

    Parameters
    ----------
    source : str or list of str or IO
        file content (str or list of str) or file stream.
        If file content contains newline ('\\\\n'), this function
        will ignore them.

    Returns
    -------
    ShankMap

    References
    ----------
    https://github.com/open-ephys-plugins/neuropixels-pxi/blob/master/Source/Formats/IMRO.h

    """
    if '\n' in source:
        source = ''.join(source.split('\n'))

    if not source.startswith('(') or not source.endswith(')'):
        raise RuntimeError('not imro format')

    type_code = -1
    ref = 0
    electrodes = []

    i = 0  # left '('
    j = source.index(')')  # right ')'
    k = 0  # count of '(...)'

    while 0 <= i < j:
        part = source[i + 1:j]

        if k == 0:  # first ()
            type_code, n = tuple(map(int, part.split(',')))
            if type_code not in PROBE_TYPE:
                raise RuntimeError(f"unsupported probe type : {type_code}")
            k += 1

        elif type_code == 0:  # NP1
            ch, bank, ref, a, l, f = tuple(map(int, part.split(' ')))
            e = Electrode(0, *_e2p(0, ch))
            e.ap_band_gain = a
            e.lf_band_gain = l
            e.ap_hp_filter = f
            electrodes.append(e)

        elif type_code == 21:  # NP 2.0, single multiplexed shank
            ch, bank, ref, ed = tuple(map(int, part.split(' ')))
            assert _e2c24(s, ed) == (bank, ch)
            electrodes.append(Electrode(0, *_e2p(21, ed)))

        elif type_code == 24:  # NP 2.0, 4-shank
            ch, s, bank, ref, ed = tuple(map(int, part.split(' ')))
            assert _e2c24(s, ed) == (bank, ch)
            electrodes.append(Electrode(s, *_e2p(24, ed)))

        else:
            raise RuntimeError(f'unsupported imro type : {type_code}')

        i = j + 1
        if i < len(source):
            if source[i] != '(':
                raise RuntimeError()

            j = source.index(')', i)
        else:
            j = -1

    ret = ShankMap(type_code, electrodes)
    ret.reference = ref
    return ret


def save_file(file: Union[str, Path], shank_map: ShankMap):
    """
    save file. This function use file extension name to identify file kinds.

    Allows:
    * imro (`.imro`)
    * shank map (`.imec.smp`)
    * channel map (`.imec.cmp`)
    * channelmap (`.channelmap`)
    * probe file (`.prb`)

    Parameters
    ----------
    file
        file path
    shank_map

    """
    if len(shank_map) != shank_map.n_channels:
        raise RuntimeError(f'channels not fully assign to {shank_map.n_channels}, only {len(shank_map)}')

    if isinstance(file, str):
        file = Path(file)

    if _endswith(file.suffixes, ['.imec', '.smp']):
        content = save_shank_map(shank_map)
    elif _endswith(file.suffixes, ['.imec', '.cmp']):
        content = save_channel_map(shank_map)
    elif _endswith(file.suffixes, ['.imro']):
        content = save_imro(shank_map)
    elif _endswith(file.suffixes, ['.channelmap']):
        content = save_channelmap(shank_map)
    elif _endswith(file.suffixes, ['.prb']):
        content = save_probe(shank_map)
    else:
        raise ValueError(f'cannot infer file type from file suffix : {file.suffixes}')

    with file.open('w') as f:
        print(content, file=f)


def save_shank_map(shank_map: ShankMap) -> str:
    """
    save shank map file (`.imec.smp`) into text.

    Parameters
    ----------
    shank_map

    Returns
    -------
    content: str

    """
    ret = []

    # header
    ret.append(','.join(map(str, [shank_map.n_shank, shank_map.n_col_shank, shank_map.n_row_shank])))
    # channels
    for ch in shank_map.electrodes:
        ret.append(' '.join(map(str, [ch.shank, ch.column, ch.row, 1 if ch.in_used else 0])))

    return '\n'.join(ret)


def save_imro(shank_map: ShankMap) -> str:
    """
    save imro file (`.imro`, imec readout) into text.

    Parameters
    ----------
    shank_map

    Returns
    -------
    content : str

    References
    ----------
    https://github.com/open-ephys-plugins/neuropixels-pxi/blob/master/Source/Formats/IMRO.h
    """
    shank_map.sort_electrode()

    # header
    ret = [f'({shank_map.probe_type},{len(shank_map.electrodes)})']

    # channels
    if shank_map.probe_type == 0:
        for ch, e in enumerate(shank_map.electrodes):
            ret.append(f'({ch} 0 {shank_map.reference} {e.ap_band_gain} {e.lf_band_gain} {1 if e.ap_hp_filter else 0})')

    elif shank_map.probe_type == 21:
        for e in shank_map.electrodes:
            electrode = e.electrode if e.electrode is not None else _p2e(21, e)
            bank, channel = _e2c21(electrode)
            ret.append(f'({channel} {bank} {shank_map.reference} {electrode})')

    elif shank_map.probe_type == 24:
        for e in shank_map.electrodes:
            electrode = e.electrode if e.electrode is not None else _p2e(24, e)
            bank, channel = _e2c24(e.shank, electrode)
            ret.append(f'({channel} {e.shank} {bank} {shank_map.reference} {electrode})')
    else:
        raise RuntimeError(f'unknown imro type : {shank_map.probe_type}')

    return ''.join(ret)


def save_channel_map(shank_map: ShankMap) -> str:
    """
    save channel map file (`.imec.cmp`) into text.

    Parameters
    ----------
    shank_map

    Returns
    -------
    content : str

    """
    count_name, count = shank_map.channel_count

    try:
        sy = count[count_name.index("SY")]
    except ValueError:
        sy = 0

    total = sum(count)
    if len(shank_map) + sy != total:
        raise RuntimeError()

    acq_index = []
    c = 0
    for name, number in zip(count_name, count):
        for channel in range(number):
            acq_index.append(f'{name}{channel};{c}')
            c += 1

    sort_index = shank_map.channel_sort_index(sy)
    acq_index = np.array(acq_index)
    return _save_channel_map(count, acq_index, sort_index)


def _save_channel_map(count: Tuple[int, ...],
                      acq_index: np.ndarray,
                      sort_index: np.ndarray) -> str:
    """
    save channel map file (`.imec.cmp`) into text.

    Parameters
    ----------
    count
    acq_index
    sort_index

    Returns
    -------
    content : str
    """
    total = sum(count)
    if len(acq_index) != total:
        raise RuntimeError(f'length of acq_index not equals to count')

    if len(sort_index) != total:
        raise RuntimeError(f'length of sort_index not equals to count')

    # header
    ret = [','.join(map(str, count))]

    # channels
    for ch in range(total):
        ret.append(' '.join([acq_index[ch], str(sort_index[ch])]))

    return '\n'.join(ret)


def save_channelmap(shank_map: ShankMap):
    """
    save channelmap file (`.channelmap`) into text.

    Parameters
    ----------
    shank_map

    Returns
    -------
    content: str

    """
    x, y = channel_coordinate(shank_map)
    x = x.astype(int)
    y = y.astype(int)

    # header
    ret = ['Probe,Data,Disconnect,X,Y,Shank']
    # channels
    for i, ch in enumerate(shank_map.electrodes):
        ret.append(','.join(map(str, [i + 1, i, 0 if ch.in_used else 1, x[i], y[i], ch.shank])))

    return '\n'.join(ret)


def save_probe(shank_map: ShankMap) -> str:
    """
    save probe file (`.prb`) into text.

    Parameters
    ----------
    shank_map

    Returns
    -------
    content: str

    References
    ----------
    https://github.com/cortex-lab/phylib/blob/master/phylib/electrode/mea.py

    """

    groups = {}
    for shank in range(shank_map.n_shank):
        groups[shank] = dict(channels=[], graph=[], geometry={})

    x, y = channel_coordinate(shank_map, s_step=0)
    for i, e in enumerate(shank_map.electrodes):
        electrode = e.electrode if e.electrode is not None else _p2e(shank_map.probe_type, e)
        bank, channel = _e2c24(e.shank, electrode)
        groups[e.shank]['channels'].append(channel)
        groups[e.shank]['geometry'][channel] = [x[i], y[i]]

    # header
    ret = [
        f'total_nb_channels = {len(shank_map)}',
        'channel_groups = ' + str(groups)
    ]

    return '\n'.join(ret)


def _iter_electrode(probe_type: int,
                    shank: _ITER = None,
                    columns: _ITER = None,
                    rows: _ITER = None,
                    blocks: _ITER = None,
                    banks: _ITER = None) -> Iterable[Tuple[int, int, int]]:
    """
    iterating the shank number, column number and row number on the map.

    Parameters
    ----------
    probe_type
    shank
        shank number. None for all shanks.
    columns
        shank number on the shank. None for all columns.
    rows
        row number on the shank. None for all rows.
        If blocks is given, means row number in the shank.
        If banks is given, means row number in the bank.
    blocks
    banks

    Returns
    -------
    iterator
        iterator of tuple of (shank, column, row)

    """
    profile = PROBE_TYPE[probe_type]
    shank = _iter(shank, profile.n_shank)
    columns = _iter(columns, profile.n_col_shank)

    if banks is not None:
        n_bank = int(math.ceil(profile.n_electrode_shank / profile.n_channels))
        n_row_bank = profile.n_channels // 2
        banks = _iter(banks, n_bank)
        if blocks is not None:
            n_row_block = profile.n_electrode_block // 2
            blocks = _iter(blocks, profile.n_channels // profile.n_electrode_block)
            rows = _iter(rows, profile.n_electrode_block // 2)
        else:
            n_row_block = 1
            blocks = (0,)
            rows = _iter(rows, profile.n_channels // 2)
    elif blocks is not None:
        n_row_bank = 1
        n_row_block = profile.n_electrode_block // 2
        banks = (0,)
        blocks = _iter(blocks, profile.n_electrode_shank // profile.n_electrode_block)
        rows = _iter(rows, n_row_block)
    else:
        n_row_bank = 1
        n_row_block = 1
        banks = (0,)
        blocks = (0,)
        rows = _iter(rows, profile.n_row_shank)

    for k in banks:
        for b in blocks:
            for _r in rows:
                r = _r + b * n_row_block + k * n_row_bank
                for s in shank:
                    for c in columns:
                        yield s, c, r


def assign_channel_clear(shank_map: ShankMap,
                         shank: _ITER = None,
                         columns: _ITER = None,
                         rows: _ITER = None,
                         blocks: _ITER = None,
                         banks: _ITER = None) -> List[Electrode]:
    """
    remove electrode from map.

    **Usage Example**

    clear all

    >>> assign_channel_clear(s)

    clear one of shank

    >>> assign_channel_clear(s, shank=1)

    Parameters
    ----------
    shank_map
    shank
        shank number. None for all shanks.
    columns
        shank number on the shank. None for all columns.
    rows
        row number on the shank. None for all rows.
        If blocks is given, means row number in the shank.
        If banks is given, means row number in the bank.
    blocks
    banks

    Returns
    -------
    electrodes : list of Electrode
        removed electrodes

    """
    ret = []

    if shank is None and columns is None and rows is None and blocks is None:
        ret = list(shank_map.electrodes)
        shank_map.electrodes.clear()
    else:
        shank = _iter(shank, shank_map.n_shank)
        columns = _iter(columns, shank_map.n_col_shank)

        for _, _, r in _iter_electrode(shank_map.probe_type, 0, 0, rows, blocks, banks):
            ret.extend(shank_map.del_electrode(shank, columns, r))

    return ret


def assign_channel_set(shank_map: ShankMap,
                       shank: _ITER = None,
                       columns: _ITER = None,
                       rows: _ITER = None,
                       blocks: _ITER = None,
                       banks: _ITER = None) -> List[Electrode]:
    """
    add electrode into map.

    **Use Example**

    `new_np24_imro_single_shank(s, row=0)`

    >>> assign_channel_set(s, shank=0, rows=range(0, 48 * 4))

    `new_np24_imro_stripe(s, row=0)`

    >>> assign_channel_set(s, rows=range(0, 48))

    Parameters
    ----------
    shank_map
    shank
        shank number. None for all shanks.
    columns
        shank number on the shank. None for all columns.
    rows
        row number on the shank. None for all rows.
        If blocks is given, means row number in the shank.
        If banks is given, means row number in the bank.
    blocks
    banks

    Returns
    -------
    electrodes : list of Electrode
        created electrodes

    """
    ret = []
    try:
        for s, c, r in _iter_electrode(shank_map.probe_type, shank, columns, rows, blocks, banks):
            try:
                e = shank_map.add_electrode(s, c, r, exist_ok=True)
            except ChannelHasUsedError:
                pass
            else:
                ret.append(e)
    except OutOfChannelMaxNumberError:
        pass

    return ret


def assign_channel_random(shank_map: ShankMap,
                          times: Optional[int] = None,
                          shank: _ITER = None,
                          columns: _ITER = None,
                          rows: _ITER = None,
                          blocks: _ITER = None,
                          banks: _ITER = None) -> List[Electrode]:
    """
    add electrode with random select position into map.

    Parameters
    ----------
    shank_map
    times
        how many electrode need to add. None for add to limitation number.
    shank
        shank number. None for all shanks.
    columns
        shank number on the shank. None for all columns.
    rows
        row number on the shank. None for all rows.
        If blocks is given, means row number in the shank.
        If banks is given, means row number in the bank.
    blocks
    banks

    Returns
    -------
    electrodes : list of Electrode
        created electrodes

    Raises
    ------
    OutOfChannelMaxNumberError
        if `times` over the limitation

    """
    total = PROBE_TYPE[shank_map.probe_type].n_channels
    shank = _iter(shank, shank_map.n_shank)
    columns = _iter(columns, shank_map.n_col_shank)

    rows = [r for _, _, r in _iter_electrode(shank_map.probe_type, 0, 0, rows, blocks, banks)]

    if times is None:
        times = total - len(shank_map)

    times = min(times, len(shank) * len(columns) * len(rows))
    OutOfChannelMaxNumberError.raise_if_over(shank_map.probe_type, len(shank_map) + times)

    ret = []
    while len(ret) < times:
        s = random.choice(shank)
        c = random.choice(columns)
        r = random.choice(rows)

        try:
            e = shank_map.add_electrode(s, c, r, exist_ok=None)
        except ChannelHasUsedError:
            pass
        else:
            if e is not None:
                ret.append(e)

    return ret


def new_np24_imro_single_shank(shank: int, row: int = 0) -> ShankMap:
    """
    create a new shank map with pattern that all channel the located on one shank.

    ::

        624▕ ▏▕ ▏▕ ▏▕ ▏
        576▕ ▏▕ ▏▕ ▏▕ ▏
        528▕ ▏▕ ▏▕ ▏▕ ▏
        480▕ ▏▕ ▏▕ ▏▕ ▏
        432▕ ▏▕ ▏▕ ▏▕ ▏
        384▕ ▏▕ ▏▕ ▏▕ ▏
        336▕ ▏▕ ▏▕ ▏▕ ▏
        288▕ ▏▕ ▏▕ ▏▕ ▏
        240▕ ▏▕ ▏▕ ▏▕ ▏
        192▕ ▏▕ ▏▕ ▏▕ ▏
        144▕█▏▕ ▏▕ ▏▕ ▏
         96▕█▏▕ ▏▕ ▏▕ ▏
         48▕█▏▕ ▏▕ ▏▕ ▏
          0▕█▏▕ ▏▕ ▏▕ ▏
            ╹  ╹  ╹  ╹

    Parameters
    ----------
    shank
    row
        beginning row from tip.

    Returns
    -------
    ShankMap

    """
    if not (0 <= shank < PROBE_TYPE[24].n_shank):
        raise ValueError(f'shank out of range : {shank}')
    if not (0 <= row and row + 48 * 4 < PROBE_TYPE[24].n_row_shank):
        raise ValueError(f'bottom row out of range : {row}')

    s = ShankMap(24)
    assign_channel_set(s, shank=shank, rows=range(row, row + 48 * 4))
    return s


def new_np24_imro_stripe(row: int = 0) -> ShankMap:
    """
    create a new shank map with pattern that channel the located on all shanks.

    ::

        624▕ ▏▕ ▏▕ ▏▕ ▏
        576▕ ▏▕ ▏▕ ▏▕ ▏
        528▕ ▏▕ ▏▕ ▏▕ ▏
        480▕ ▏▕ ▏▕ ▏▕ ▏
        432▕ ▏▕ ▏▕ ▏▕ ▏
        384▕ ▏▕ ▏▕ ▏▕ ▏
        336▕ ▏▕ ▏▕ ▏▕ ▏
        288▕ ▏▕ ▏▕ ▏▕ ▏
        240▕ ▏▕ ▏▕ ▏▕ ▏
        192▕ ▏▕ ▏▕ ▏▕ ▏
        144▕ ▏▕ ▏▕ ▏▕ ▏
         96▕ ▏▕ ▏▕ ▏▕ ▏
         48▕ ▏▕ ▏▕ ▏▕ ▏
          0▕█▏▕█▏▕█▏▕█▏
            ╹  ╹  ╹  ╹

    Parameters
    ----------
    row
        beginning row from tip.

    Returns
    -------
    ShankMap

    """
    if not (0 <= row and row + 48 < PROBE_TYPE[24].n_row_shank):
        raise ValueError(f'bottom row out of range : {row}')

    s = ShankMap(24)
    assign_channel_set(s, rows=range(row, row + 48))
    return s


def new_np24_imro_uniform() -> ShankMap:
    """
    create a new shank map with pattern that all channel the located uniformly on the 1/3 tip of  shanks.

    ::

                :
                :
        386▕ ▏▕ ▏▕ ▏▕ ▏
        384▕ ▏▕ ▏▕ ▏▕ ▏
        382▕ ▏▕ ▏▕▖▏▕▘▏
        380▕▖▏▕▘▏▕ ▏▕ ▏
                :
                :
         14▕ ▏▕ ▏▕▗▏▕▝▏
         12▕▗▏▕▝▏▕ ▏▕ ▏
         10▕ ▏▕ ▏▕▖▏▕▘▏
          8▕▖▏▕▘▏▕ ▏▕ ▏
          6▕ ▏▕ ▏▕▗▏▕▝▏
          4▕▗▏▕▝▏▕ ▏▕ ▏
          2▕ ▏▕ ▏▕▖▏▕▘▏
          0▕▖▏▕▘▏▕ ▏▕ ▏
            ╹  ╹  ╹  ╹
    Returns
    -------
    ShankMap

    """
    s = ShankMap(24)
    assign_channel_set(s, shank=0, columns=0, rows=range(0, 192, 8))
    assign_channel_set(s, shank=1, columns=0, rows=range(1, 192, 8))
    assign_channel_set(s, shank=2, columns=0, rows=range(2, 192, 8))
    assign_channel_set(s, shank=3, columns=0, rows=range(3, 192, 8))
    assign_channel_set(s, shank=0, columns=1, rows=range(4, 192, 8))
    assign_channel_set(s, shank=1, columns=1, rows=range(5, 192, 8))
    assign_channel_set(s, shank=2, columns=1, rows=range(6, 192, 8))
    assign_channel_set(s, shank=3, columns=1, rows=range(7, 192, 8))
    assign_channel_set(s, shank=0, columns=1, rows=range(192, 384, 8))
    assign_channel_set(s, shank=1, columns=1, rows=range(193, 384, 8))
    assign_channel_set(s, shank=2, columns=1, rows=range(194, 384, 8))
    assign_channel_set(s, shank=3, columns=1, rows=range(195, 384, 8))
    assign_channel_set(s, shank=0, columns=0, rows=range(196, 384, 8))
    assign_channel_set(s, shank=1, columns=0, rows=range(197, 384, 8))
    assign_channel_set(s, shank=2, columns=0, rows=range(198, 384, 8))
    assign_channel_set(s, shank=3, columns=0, rows=range(199, 384, 8))
    return s


def new_np24_imro_shankN_highdensity(shank: int) -> ShankMap:
    """
    create a new shank map with pattern that all channel the located uniformly on the 1/3 tip of  shanks.

    ::

                :
                :
        386▕ ▏▕ ▏▕ ▏▕ ▏
        384▕ ▏▕ ▏▕ ▏▕ ▏
        382▕▚▏▕ ▏▕ ▏▕ ▏
        380▕▚▏▕ ▏▕ ▏▕ ▏
                :
                :
         14▕▞▏▕ ▏▕ ▏▕ ▏
         12▕▞▏▕ ▏▕ ▏▕ ▏
         10▕▞▏▕ ▏▕ ▏▕ ▏
          8▕▞▏▕ ▏▕ ▏▕ ▏
          6▕▞▏▕ ▏▕ ▏▕ ▏
          4▕▞▏▕ ▏▕ ▏▕ ▏
          2▕▞▏▕ ▏▕ ▏▕ ▏
          0▕▞▏▕ ▏▕ ▏▕ ▏
            ╹  ╹  ╹  ╹

    Parameters
    ----------
    shank

    Returns
    -------
    ShankMap

    """
    s = ShankMap(24)
    assign_channel_set(s, shank=shank, columns=0, rows=range(0, 192, 4))
    assign_channel_set(s, shank=shank, columns=1, rows=range(1, 192, 4))
    assign_channel_set(s, shank=shank, columns=0, rows=range(2, 192, 4))
    assign_channel_set(s, shank=shank, columns=1, rows=range(3, 192, 4))
    assign_channel_set(s, shank=shank, columns=1, rows=range(192, 384, 4))
    assign_channel_set(s, shank=shank, columns=0, rows=range(193, 384, 4))
    assign_channel_set(s, shank=shank, columns=1, rows=range(194, 384, 4))
    assign_channel_set(s, shank=shank, columns=0, rows=range(195, 384, 4))
    return s


def print_probe(shank_map: Union[ShankMap, Sequence[ShankMap]],
                file=None,
                mode='ascii',
                index: Optional[Literal['rows', 'um']] = 'rows',
                index_remind=False,
                truncate_top=False,
                selected_channels: List[int] = None) -> Optional[str]:
    """
    print probe in graph text.

    Parameters
    ----------
    shank_map: ShankMap or tuple of ShankMap
        a map, or tuple of map to print them side be side.
    file
        None to str, print to sys.stdout, or file stream.
    mode : {'ascii', 'unicode'}
        graph mode
    index : {'rows', 'um'}
        print row index ('rows') or distance from tip ('um') beside first probe.
    index_remind
        print row index beside all probes.
    truncate_top
        do not print the empty channel from top.
    selected_channels
        highlight selected channels in red.

    Returns
    -------
    content: str
        if `file` is None

    """
    if mode == 'ascii':
        _print_probe = _print_probe_ascii
    elif mode == 'unicode':
        _print_probe = _print_probe_unicode
    else:
        raise ValueError()

    empty_rows = 0

    if isinstance(shank_map, ShankMap):
        buffer, empty_rows = _print_probe(shank_map, index=index, selected_channels=selected_channels)
    else:
        buffer = None
        max_pos = 0
        for _map in shank_map:
            if buffer is None:
                buffer, empty_rows = _print_probe(_map, index=index, selected_channels=selected_channels)
            else:
                _buf, _ec = _print_probe(_map, index=index_remind)
                for ln in range(min(len(buffer), len(_buf))):
                    buffer[-1 - ln] = buffer[-1 - ln] + ' ' * (max_pos - len(buffer[-1 - ln])) + '  ' + _buf[-1 - ln]

                if len(buffer) < len(_buf):
                    empty_rows = min(_ec, empty_rows + len(_buf) - len(buffer))
                    for ln in range(len(buffer), len(_buf)):
                        buffer.insert(0, ' ' * max_pos + '  ' + _buf[-1 - ln])
                else:
                    empty_rows = min(_ec, empty_rows)

            max_pos = max(map(len, buffer))

    if truncate_top:
        buffer = buffer[max(0, empty_rows - 1):]

    if file is None:
        return '\n'.join(buffer)
    elif file == print:
        print('\n'.join(buffer))
    else:
        for line in buffer:
            print(line, file=file)


def _print_probe_ascii(shank_map: ShankMap,
                       index: Optional[Literal['rows', 'um']],
                       selected_channels: List[int] = None,
                       **kwargs) -> Tuple[List[str], int]:
    # TODO not test with n_column > 2
    blank = ['|']
    for col in range(shank_map.n_col_shank):
        blank.append(' ')
    blank.append('|')

    tip = [['\\'], ['/']]
    for col in range(shank_map.n_col_shank // 2):
        tip[0].append('\\')
        tip[1].append('/')
    tip = ''.join(tip[0]) + ''.join(tip[1])

    def format_channel(ch: Electrode):
        if selected_channels is not None \
                and ch.electrode is not None \
                and _e2c(shank_map.probe_type, ch.shank, ch.electrode)[1] in selected_channels:
            return '\033[1;31mE\033[m'
        else:
            return 'E'

    top_channel = 0
    buffer = []
    for shank in range(shank_map.n_shank):
        if len(buffer) == 0:
            for row in range(shank_map.n_row_shank):
                buffer.append(list(blank))
            buffer.append([tip])
        else:
            for row in range(shank_map.n_row_shank):
                buffer[row].extend(blank)
            buffer[-1].append(tip)

        for ch in shank_map.electrodes:
            if ch.shank == shank:
                buffer[-ch.row - 2][ch.column - 3] = format_channel(ch)
                top_channel = max(top_channel, ch.row)

    if index == 'rows':
        for row in range(shank_map.n_row_shank):
            buffer[-row - 2].insert(0, f'{row:3d}')
        buffer[-1].insert(0, '   ')
    elif index == 'um':
        r = PROBE_TYPE[shank_map.probe_type].r_space
        for row in range(shank_map.n_row_shank):
            buffer[-row - 2].insert(0, f'{row * r:4d}')
        buffer[-1].insert(0, '   ')

    return [''.join(line) for line in buffer], shank_map.n_row_shank - top_channel


_PRINT_PROBE_UNICODE_SYMBOL = {
    -1: '▕',
    -2: '▏',
    # 0x02 0x08
    # 0x01 0x04
    0: ' ',
    1: '▖',
    2: '▘',
    3: '▌',
    4: '▗',
    5: '▄',
    6: '▚',
    7: '▙',
    8: '▝',
    9: '▞',
    10: '▀',
    11: '▛',
    12: '▐',
    13: '▟',
    14: '▜',
    15: '█',
}


def _print_probe_unicode(shank_map: ShankMap,
                         index: Optional[Literal['rows', 'um']],
                         **kwargs) -> Tuple[List[str], int]:
    # TODO not test with n_column > 2
    symbol = _PRINT_PROBE_UNICODE_SYMBOL

    if shank_map.n_col_shank == 2:
        tip = ' ╹ '
    else:
        tip = ' ◥◤ '
        raise RuntimeError(f'column {shank_map.n_col_shank} plot not supported yet')

    blank = [-1]
    for col in range(shank_map.n_col_shank // 2):
        blank.append(0)
    blank.append(-2)

    top_channel = 0
    buffer = [[] for _ in range(shank_map.n_row_shank // 2)]
    for shank in range(shank_map.n_shank):
        for row in range(shank_map.n_row_shank // 2):
            buffer[row].extend(blank)

        for ch in shank_map.electrodes:
            if ch.shank == shank:
                ci = ch.column // 2
                cj = ch.column % 2
                ri = ch.row // 2
                rj = ch.row % 2

                try:
                    buffer[-ri - 1][ci - 2] |= (1 if cj == 0 else 4) * (1 if rj == 0 else 2)
                except IndexError:
                    pass

                top_channel = max(top_channel, ch.row)

    buffer = [''.join(map(symbol.__getitem__, line)) for line in buffer]
    buffer.append(tip * shank_map.n_shank)

    if index == 'rows':
        for row in range(shank_map.n_row_shank // 2):
            buffer[-row - 2] = f'{row * 2:3d}{buffer[-row - 2]}'
        buffer[-1] = f'   {buffer[-1]}'
    elif index == 'um':
        r = PROBE_TYPE[shank_map.probe_type].r_space
        for row in range(shank_map.n_row_shank // 2):
            buffer[-row - 2] = f'{r * row * 2:4d}{buffer[-row - 2]}'
        buffer[-1] = f'   {buffer[-1]}'

    return buffer, (shank_map.n_row_shank - top_channel) // 2


def plot_probe(shank_map: ShankMap,
               plot_electrode=False,
               channel_style=None,
               unused_channel_style=None,
               electrode_style=None,
               probe_style=None,
               ax=None):
    """
    plot probe with matplotlib.

    Parameters
    ----------
    shank_map
    plot_electrode
        plot all electrodes block.
    channel_style : dict
        channel (used electrode) plotting style. keywords of ax.scatter
    unused_channel_style : dict
        channel (unused electrode) plotting style, overwrite channel_style. keywords of ax.scatter
    electrode_style : dict
        electrode (unused channel) plotting style. keywords of ax.scatter
    probe_style : dict
        probe shape plotting style. keywords of ax.plot
    ax : matplotlib.axes.Axes

    Returns
    -------

    """
    from matplotlib.patches import Rectangle

    profile = PROBE_TYPE[shank_map.probe_type]

    default_channel_style = dict(color='b')
    if channel_style is not None:
        default_channel_style.update(channel_style)

    default_unused_channel_style = dict(color='y')
    if channel_style is not None:
        default_unused_channel_style.update(channel_style)
    if unused_channel_style is not None:
        default_unused_channel_style.update(unused_channel_style)

    default_electrode_style = dict(color='k', fill=False)
    if electrode_style is not None:
        default_electrode_style.update(electrode_style)

    default_probe_style = dict(color='k', linewidth=1)
    if probe_style is not None:
        default_probe_style.update(probe_style)

    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()

    v_step = profile.r_space
    h_step = profile.c_space
    s_step = profile.s_space

    def _plot_electrode(x: np.ndarray, y: np.ndarray, w: float, h: float, **kwargs):
        for i, j in zip(x - w // 2, y - h // 2):
            r = Rectangle((float(i), float(j)), w, h, **kwargs)
            ax.add_artist(r)

    if plot_electrode:
        n = profile.n_electrode_shank
        x = np.zeros((n,))
        y = np.zeros((n,))

        for c in range(profile.n_col_shank):
            x[c::profile.n_col_shank] = h_step * c

            if c == 0:
                y[0::profile.n_col_shank] = np.arange(n // profile.n_col_shank) * v_step
            else:
                y[c::profile.n_col_shank] = y[0::profile.n_col_shank]

        for shank in range(profile.n_shank):
            _plot_electrode(x + shank * s_step, y, 12, 12, **default_electrode_style)

    x, y = channel_coordinate(shank_map)
    u = np.array([it.in_used for it in shank_map.electrodes])
    _plot_electrode(x[u], y[u], 10, 10, **default_channel_style)
    _plot_electrode(x[~u], y[~u], 10, 10, **default_unused_channel_style)

    height = 640 * v_step
    width = h_step * (profile.n_col_shank - 1) + h_step // 2
    y0 = -v_step
    y1 = -2 * v_step  # tip length

    for sh in range(profile.n_shank):
        x0 = sh * s_step - h_step // 4
        ax.plot(
            [x0, x0, x0 + width // 2, x0 + width, x0 + width],
            [height, y0, y1, y0, height],
            **default_probe_style
        )

    ax.set_xlim(-16, 3 * s_step + 64)
    ax.set_ylim(-4 * v_step, 10000)
    ax.set_xlabel('(um)')
    ax.set_ylabel('(um)')
    ax.set_title('NP2.0 MS shank view')

    return ax


def channel_coordinate(shank_map: ShankMap,
                       s_step: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    get coordinate of channels.

    Parameters
    ----------
    shank_map
    s_step
        overwrite (horizontal) distance between shanks.

    Returns
    -------
    x
    y

    """
    info = PROBE_TYPE[shank_map.probe_type]
    h_step = info.c_space
    v_step = info.r_space
    s_step = info.s_space if s_step is None else s_step

    t = len(shank_map.electrodes)
    x = np.zeros((t,))
    y = np.zeros((t,))

    for i, e in enumerate(shank_map.electrodes):
        x[i] = s_step * e.shank + h_step * e.column
        y[i] = v_step * e.row

    return x, y


def electrode_coordinate(profile: Union[ShankMap, ProbeProfile]) -> np.ndarray:
    if isinstance(profile, ShankMap):
        profile = profile.probe_profile

    y = profile.r_space * np.arange(profile.n_row_shank)
    x = profile.c_space * np.arange(profile.n_col_shank)
    s = profile.s_space * np.arange(profile.n_shank)
    x = np.add.outer(x, s).ravel()
    i, j = np.mgrid[0:len(x), 0:len(y)]
    return np.vstack([
        x[i].ravel(), y[j].ravel()
    ]).T
