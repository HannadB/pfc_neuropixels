"""
================================================================
Spike collection (:mod:`fklab.spikes.Kilosort.spike_collection`)
================================================================

.. currentmodule:: fklab.spikes.Kilosort.spike_collection

Create a spike collection from the kilosort output.
1 array by spike containing the most present channels signals filtered and windowed around the spike
save as zarr file

"""
import os
from pathlib import Path

import numpy as np
import yaml
import zarr

from .utilities_kilosort import KiloSortResult

__all__ = ["Data2SpikeCollection"]

# TODO: Check for the error = last peak
class Data2SpikeCollection(KiloSortResult):
    """Transform the Kilosort data in a spike collection.

    Attributes
    ----------
    path_to_params: str
        parameter file from the Kilosort folder
    window_size : int
        Time of the spike window in ms
    nbr_channels: int
        Neighbor channel in each spike window

    """

    def __init__(self, path_to_param, window_size, nbr_channels):

        super().__init__(path_to_param)
        self.filter_taps = None
        self.window_size = self.time_step(window_size / 1000)
        self.nbr_channels = nbr_channels
        path = Path(path_to_param)
        self.spike_path = os.path.join(str(path.parent), "spikes.zarr")
        self.metadata_path = os.path.join(str(path.parent), "metadata.yaml")

    def data2spike(
        self, spike_id=None, append=False, shunk=100, filtering=True, filter_taps=None
    ):
        """Transform raw_data to filtered spike bank.

        step 1: select a spike time (sample where a spike occur)
        step 2: find the channel where the spike is maximum
        step 3: find its neighboroud channels
        step 4: for each selected channel : filtering is needed and cuted to the size of the windows
        step 5: the spike from all the selected channels is saved in zarr file
        """
        if not spike_id:
            spike_id = range(len(self.spike_time))

        if shunk > len(spike_id):
            shunk = len(spike_id)

        block = np.zeros((shunk, self.nbr_channels, self.window_size))
        shunk_id = 0

        spike_id_created = []
        meta = {"shunk": shunk, "filtering": filtering, "filter_taps": filter_taps}

        if os.path.exists(self.spike_path) and append:
            with open(self.metadata_path, "r") as file:
                data = yaml.safe_load(file)
                meta = data["meta"]
                spike_id_created = data["spike_id"]

            if (
                meta["shunk"] != shunk
                or meta["filtering"] != filtering
                or meta[filter_taps] != filter_taps
            ):
                raise (
                    "Impossible to append a spike collection with different metadata \n Existing metadata = "
                    + meta
                )

        spike_id_created.extend(spike_id)
        with open(self.metadata_path, "w") as file:
            yaml.safe_dump({"meta": meta, "spike_id": spike_id_created}, file)

        for bank_index, spike_index in enumerate(spike_id):
            print(str(bank_index + 1) + " / " + str(len(spike_id)))
            spike_time = self.spike_time[spike_index]
            template_id = self.spike_template[spike_index]
            near_channels = self.get_channels_for_template(
                int(template_id), count=self.nbr_channels, sort_channel=True
            )
            filt_segment = np.zeros((self.nbr_channels, self.window_size))
            for id_ch, channel in enumerate(near_channels):
                filt_segment[id_ch, :] = self._get_spike_waveform(
                    channel, int(spike_time), filter_taps=filter_taps, filtering=filtering
                )

            if bank_index == shunk - 1:
                if append and os.path.exists(self.spike_path):
                    z = zarr.open(
                        self.spike_path,
                        mode="w",
                        shape=(shunk, self.nbr_channels, self.window_size),
                        dtype="f8",
                    )
                    block[shunk_id] = filt_segment
                    z.append(block)
                    shunk_id = 0
                else:
                    z = zarr.create(
                        shape=(shunk, self.nbr_channels, self.window_size),
                        store=self.spike_path,
                        overwrite=True,
                        dtype="f8",
                    )
                    block[shunk_id] = filt_segment
                    z[...] = block
                    shunk_id = 0

            elif shunk_id == shunk:
                z.append(block)
                shunk_id = 0
                block[shunk_id] = filt_segment

            else:
                block[shunk_id] = filt_segment
                shunk_id = shunk_id + 1

    # Overload the kilosort method to cut the signal in our specific window
    def _get_spike_waveform(self, channel, spike_time, filter_taps=None, filtering=True):

        data, spike_time = super(Data2SpikeCollection, self)._get_spike_waveform(
            channel, spike_time, filter_taps=filter_taps, filtering=filtering
        )
        data = data[
            spike_time
            - int(self.window_size / 2) : spike_time
            + int(self.window_size / 2)
        ]
        return np.array(data - np.mean(data))
