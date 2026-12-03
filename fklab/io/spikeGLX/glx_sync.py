from pathlib import Path
from typing import Union

import numpy as np

from fklab.io.spikeGLX.utilities_glx import Glx

__all__ = ["glx_extra_sync_signal"]


def glx_extra_sync_signal(glx_file, *concat_file):
    """Get synchronize signal from glx files.

    Parameters
    ----------
    glx_file : Union[str, Path, Glx]
        glx file or Glx instance.
    concat_file
        other glx files need to be concatenated. It is used for a interrupted session,
        which recording system stored them into two or move files.

    Returns
    -------
    np.ndarray
        event time data, 2D matrix with shape (N, 2) contains (time_start, time_stop).

    """
    glx = _ensure_glx_file(glx_file)
    ret = _glx_extra_sync_signal(glx)

    if len(concat_file) == 0:
        return ret

    ret = [ret]

    offset = glx.time_duration
    for _file in concat_file:
        _glx = _ensure_glx_file(_file)

        if glx.sample_rate != _glx.sample_rate:
            # XXX is possible to make this testing before first _glx_extra_sync_signal for early fail
            raise RuntimeError("sample rate mis-match")

        ret.append(_glx_extra_sync_signal(_glx) + offset)
        offset += _glx.time_duration

    return np.vstack(ret)


def _glx_extra_sync_signal(glx: Glx) -> np.ndarray:
    from scipy.stats import mode

    sync_channel = glx.data[glx.sync_channel]

    sync_change = np.diff(sync_channel, prepend=sync_channel[0])
    r1 = sync_change > 0
    f1 = sync_change < 0

    rv = mode(sync_channel[r1])
    if len(rv.mode) != 1:
        raise RuntimeError('mode value not unique')
    rv = rv.mode[0]

    r2 = sync_channel == rv
    r1 = np.logical_and(r1, r2, out=r1)

    f1 = np.logical_and(f1, np.roll(r2, shift=1), out=f1)

    t_r = np.nonzero(r1)[0] / glx.sample_rate
    t_f = np.nonzero(f1)[0] / glx.sample_rate

    ret = []
    i = 0
    j = 0
    tf = 0
    while True:
        try:
            tr = t_r[i]
            while tr < tf:
                i += 1
                tr = t_r[i]

            tf = t_f[j]
            while tf < tr:
                j += 1
                tf = t_f[j]
        except IndexError:
            break
        else:
            ret.append((tr, tf))
            i += 1
            j += 1

    return np.array(ret)


def _ensure_glx_file(file: Union[str, Path, Glx]) -> Glx:
    if isinstance(file, Glx):
        return file

    elif isinstance(file, (str, Path)):
        return Glx(file)

    else:
        raise TypeError(f"not a glx file : {file}")
