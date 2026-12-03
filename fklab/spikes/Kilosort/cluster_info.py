import numpy as np

from fklab.utilities.data_base import data_field_property
from fklab.utilities.data_base import DataBase


class ClusterInfoV2(DataBase):
    FIELD = (
        "id",
        "Amplitude",
        "ContamPct",
        "KSLabel",
        "amp",
        "ch",
        "depth",
        "fr",
        "group",
        "n_spikes",
        "sh",
    )
    DTYPE = (
        np.int,
        np.float,
        np.float,
        np.dtype("U5"),
        np.float,
        np.int,
        np.float,
        np.float,
        np.dtype("U5"),
        np.int,
        np.int,
    )

    id: np.ndarray = data_field_property(0)
    Amplitude: np.ndarray = data_field_property(1)
    ContamPct: np.ndarray = data_field_property(2)
    KSLabel: np.ndarray = data_field_property(3)
    amp: np.ndarray = data_field_property(4)
    channel: np.ndarray = data_field_property(5)
    depth: np.ndarray = data_field_property(6)
    firing_rate: np.ndarray = data_field_property(7)
    group: np.ndarray = data_field_property(8)
    n_spikes: np.ndarray = data_field_property(9)
    shank: np.ndarray = data_field_property(10)

    __slots__ = ()

    def __init__(self, data):
        super().__init__(data)

    @classmethod
    def load(cls, path) -> "ClusterInfoV2":
        if path is None:
            raise FileNotFoundError("load ClusterInfo with None path")

        dtype = np.dtype(list(zip(cls.FIELD, cls.DTYPE)))

        return ClusterInfoV2(
            np.loadtxt(
                path,
                dtype=dtype,
                delimiter="\t",
                skiprows=1,
                converters={
                    # When a cluster is split into two clusters,
                    1: lambda it: float(it) if len(it) else np.nan,  # Amplitude may empty
                    2: lambda it: float(it) if len(it) else np.nan,  # ContamPct may empty
                    4: lambda fr: fr.replace(b" spk/s", b"")
                },
            )
        )


class ClusterInfoV1(DataBase):
    FIELD = ("id", "amp", "channel", "depth", "firing_rate", "group", "n_spikes", "shank")
    DTYPE = (np.int, np.float, np.int, np.float, np.float, np.dtype("U5"), np.int, np.int)

    id: np.ndarray = data_field_property(0)
    amp: np.ndarray = data_field_property(1)
    channel: np.ndarray = data_field_property(2)
    depth: np.ndarray = data_field_property(3)
    firing_rate: np.ndarray = data_field_property(4)
    group: np.ndarray = data_field_property(5)
    n_spikes: np.ndarray = data_field_property(6)
    shank: np.ndarray = data_field_property(7)

    __slots__ = ()

    def __init__(self, data):
        super().__init__(data)

    @classmethod
    def load(cls, path) -> "ClusterInfoV1":
        if path is None:
            raise FileNotFoundError("load ClusterInfo with None path")

        dtype = np.dtype(list(zip(cls.FIELD, cls.DTYPE)))

        return ClusterInfoV1(
            np.loadtxt(
                path,
                dtype=dtype,
                delimiter=",",
                skiprows=1,
                converters={4: lambda fr: fr.replace(b" spk/s", b"")},
            )
        )


if __name__ == "__main__":
    from fklab.utilities.data_base import main

    main(ClusterInfoV1)
