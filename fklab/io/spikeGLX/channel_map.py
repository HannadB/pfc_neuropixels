"""Data class for kilosort data.channelmap.

CSV header
----------

```
'Probe', 'Data', 'Disconnect', 'X', 'Y', 'Shank'
```

"""
from typing import List
from typing import Union

import numpy as np

from fklab.utilities.data_base import data_field_property
from fklab.utilities.data_base import DataBase


class ChannelMap(DataBase):
    FIELD = ("Probe", "Data", "Disconnect", "X", "Y", "Shank")
    DTYPE = (np.int, np.int, np.int, np.int, np.int, np.int)

    probe = data_field_property(0)
    channel = data_field_property(1)
    disconnect = data_field_property(2)
    x = data_field_property(3)
    y = data_field_property(4)
    shank = data_field_property(5)

    __slots__ = ()

    def __init__(self, data):
        super().__init__(data)

    def indexes(self, channel_index=None):
        """Get a index array help user extra channels from raw data (before kilosort).

        Returns
        -------
        array

        """
        # field probe is 1-base array, XXX really?
        p = self.probe - 1

        if channel_index is None:
            return p
        else:
            return p[channel_index]

    def missing_probe(self):
        """Get missing probes.

        Returns
        -------
        probes
            list of probe number, 1-base

        """
        ret = []

        p = self.probe
        c = self.channel

        d = p - c
        m = d > 1
        while np.count_nonzero(m) > 0:
            ret.append(p[np.nonzero(m)[0][0]] - 1)

            d -= 1
            m = d > 1

        return ret

    @classmethod
    def load(cls, path):
        if path is None:
            raise FileNotFoundError("load ChannelMap with None path")

        dtype = np.dtype(list(zip(cls.FIELD, cls.DTYPE)))
        return ChannelMap(np.loadtxt(path, dtype=dtype, delimiter=",", skiprows=1))


if __name__ == "__main__":
    from .data_base import main

    main(ChannelMap)
