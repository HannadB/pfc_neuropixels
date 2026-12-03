"""
.. currentmodule:: fklab.behavior.target_tracker

Processing positions of the target

"""
import collections
import os
from pathlib import Path

import numpy as np
import pandas as pd

import fklab.behavior.preprocessing
import fklab.io.neuralynx as nlx
from fklab.camera_calibration.transformation import undistort_point
from fklab.computation_dependency_tree.core import ComputationDependencyTree

__all__ = ["DeeplabcutTargetTracker", "NlxSingleTargetTracker", "RaspberryTargetTracker"]


def _get_default_options():
    d = collections.OrderedDict()
    d["time_windows"] = collections.OrderedDict([["enabled", False], ["windows", []]])
    d["source"] = collections.OrderedDict([["path", ""], ["epoch", None]])
    d["tracking"] = collections.OrderedDict([["colors", []], ["orientation", 0]])
    d["regions"] = collections.OrderedDict(
        [["enabled", False], ["include", []], ["exclude", []]]
    )
    d["jumps"] = collections.OrderedDict(
        [["enabled", True], ["size", 20], ["duration", 0.5]]
    )
    d["small_gaps"] = collections.OrderedDict([["enabled", True], ["gap_size", 0.1]])
    d["diode_distance"] = collections.OrderedDict([["enabled", True], ["threshold", 1.5]])
    d["missing_diode"] = collections.OrderedDict([["enabled", True], ["gap_size", 0.25]])
    d["large_gaps"] = collections.OrderedDict([["enabled", True], ["gap_size", 0.5]])
    d["behavior"] = collections.OrderedDict(
        [["robust", True], ["velocity_smooth", 0.25], ["direction_smooth", 0.5]]
    )
    d["min likelihood"] = collections.OrderedDict(
        [["enabled", False], ["likelihood", 0.25]]
    )

    return d


class TargetTracker:
    def __init__(self):

        self._options = _get_default_options()
        self._tracked_colors = None
        self._color_validity = None
        self._velocity = None
        self._headdirection = None
        self._dependency_graph = ComputationDependencyTree()
        self._dependency_graph.add_computation_chain(["load", "correct", "behavior"])
        self._dependency_graph.add_computation_chain(["load", "validity"])

        self._calib_exist = False
        self._file_info = dict()
        self._time = None
        self._color_coordinates = None

        ### General ####

    def get_options(self):
        return self._options

    def load_options(self, options):
        self._options = _get_default_options()
        self._options.update(options)

    #### Calibration #####
    def load_calibration(self, calib_params):
        self._calib_exist = True
        self._camera_coeff = np.asarray(calib_params["camera coefficient"])
        self._distortion_coeff = np.asarray(calib_params["distortion coefficient"])
        self._px2cm = float(calib_params["px2cm"])
        self._calib_exist = True

    @property
    def calib_exist(self):
        return self._calib_exist

    @property
    def px2cm(self):
        return self._px2cm

    def transformDiodes(self, diode_coordinates):
        for diode in diode_coordinates:
            for index, point in enumerate(diode_coordinates[diode]):
                diode_coordinates[diode][index] = self.undistort(np.array(point))
        return diode_coordinates

    def transformVerts(self, vertices):
        vertout = self.undistort(np.array(vertices))
        return vertout

    def undistort(self, coordinate):
        undist_point = []
        if len(coordinate.shape) == 1:
            undist_point = undistort_point(
                self._camera_coeff, self._distortion_coeff, coordinate
            )
        else:
            for p in range(coordinate.shape[0]):
                point = coordinate[p, :]
                undist_point.append(
                    undistort_point(self._camera_coeff, self._distortion_coeff, point)
                )
        return (np.asarray(undist_point) * self._px2cm).astype(int)

    #### Color target/tracker ######
    def get_target_colors(self):
        return self._options["tracking"]["colors"]

    def get_tracked_colors(self):
        return self._tracked_colors

    def set_target_colors(self, colors):

        if isinstance(colors, str):
            colors = [colors]

        if not isinstance(colors, (list, tuple)):
            raise ValueError("Invalid sequence of colors")

        if not all([k in self._tracked_colors for k in colors]):
            raise ValueError("Invalid target colors.")

        if len(colors) < 0 or len(colors) > 2:
            raise ValueError("Invalid number of target colors")

        self._options["tracking"]["colors"] = colors

        self._dependency_graph.set_dirty("correct")

    @property
    def tracking_mode(self):
        n = len(self._options["tracking"]["colors"])
        if n == 0:
            raise ValueError("No target colors set.")
        return n

    @property
    def color_validity(self):
        if self._dependency_graph.is_dirty("validity"):
            self.compute_validity()
        return self._color_validity

    def compute_validity(self):
        coordinates = self.color_target_coordinates
        self._color_validity = {
            k: 100 - np.sum(np.isnan(v[:, 0])) * 100.0 / v.shape[0]
            for k, v in coordinates.items()
        }

        self._dependency_graph.set_clean("validity")

    ############# Correction - related data - ############
    def get_correction_option(self, step, option):
        return self._options[step][option]

    def set_correction_options(self, step, **kwargs):
        if not step in self._options or step in ("source", "tracking", "regions"):
            raise KeyError("Unknown correction step.")

        for k, v in kwargs.items():
            if k in self._options[step]:
                self._options[step][k] = v

        self._dependency_graph.set_dirty("correct")

    def set_jump_correction_options(self, **kwargs):
        self.set_correction_options("jumps", **kwargs)

    def set_small_gap_correction_options(self, **kwargs):
        self.set_correction_options("small_gaps", **kwargs)

    def set_target_distance_correction_options(self, **kwargs):
        self.set_correction_options("diode_distance", **kwargs)

    def set_missing_target_correction_options(self, **kwargs):
        self.set_correction_options("missing_diode", **kwargs)

    def set_large_gap_correction_options(self, **kwargs):
        self.set_correction_options("large_gaps", **kwargs)

    @property
    def corrected_target_coordinates(self):
        if self._dependency_graph.is_dirty("correct"):
            self._apply_correction()
        return self._corrected_coordinates

    def _apply_correction(self):

        data = self.color_target_coordinates
        data = [data[k] for k in self._options["tracking"]["colors"]]
        self._corrected_coordinates = fklab.behavior.preprocessing.correct_diode_coordinates(
            self._time,
            data,
            regions=False,
            jumps=self._options["jumps"],
            small_gaps=self._options["small_gaps"],
            diode_distance=self._options["diode_distance"],
            missing_diode=self._options["missing_diode"],
            large_gaps=self._options["large_gaps"],
            time_windows=self._options["time_windows"],
        )

        self._dependency_graph.set_clean("correct")

    ############# Behavior - related data - ############

    def get_orientation(self):
        return self._options["tracking"]["orientation"]

    def set_orientation(self, val):
        self._options["tracking"]["orientation"] = float(val)
        self._dependency_graph.set_dirty("behavior")

    def get_behavior_option(self, option):
        return self._options["behavior"][option]

    def set_behavior_options(self, **kwargs):

        for k, v in kwargs.items():
            if k in self._options["behavior"]:
                self._options["behavior"][k] = v

        self._dependency_graph.set_dirty("behavior")

    @property
    def behavior(self):
        update = False
        if self._dependency_graph.is_dirty("behavior"):
            self._compute_behavior()
            update = True
        return (
            update,
            dict(
                time=self._time,
                position=self._position,
                velocity=self._velocity,
                head_direction=self._headdirection,
            ),
        )

    def _compute_behavior(self):

        self._dependency_graph.set_clean("behavior")

        dx = 1.0 / self._file_info["fs"]
        coordinates = self.corrected_target_coordinates
        if len(coordinates) == 0:
            self._position = np.full((len(self._time), 2), np.nan)
        else:
            self._position = fklab.behavior.preprocessing.compute_position(
                coordinates, robust=self._options["behavior"]["robust"]
            )

            self._velocity = fklab.behavior.preprocessing.compute_velocity(
                self._position, dx=dx, smooth=self._options["behavior"]["velocity_smooth"]
            )

        if len(coordinates) == 2:
            self._headdirection = fklab.behavior.preprocessing.compute_head_direction(
                coordinates[0],
                coordinates[1],
                dx=dx,
                orientation=self._options["tracking"]["orientation"],
                smooth=self._options["behavior"]["direction_smooth"],
            )
        else:
            self._headdirection = np.full(self._velocity.shape, np.nan)

    ########### Reload data ################
    @property
    def info(self):
        return self._file_info

    def get_source(self):
        return self._options["source"].copy()

    def set_source(self, epoch):

        self._options["source"]["path"] = self._file_info["filename"]
        self._options["source"]["epoch"] = epoch[next(iter(epoch))]

        # remove any no-tracked colors
        self._options["tracking"]["colors"] = [
            x for x in self._options["tracking"]["colors"] if x in self._tracked_colors
        ]

        if len(self._options["tracking"]["colors"]) == 0:
            if len(self._tracked_colors) >= 2:
                self._options["tracking"]["colors"] = self._tracked_colors[0:2]
            else:
                self._options["tracking"]["colors"] = ["blue", "red"]
                self._tracked_colors = ["blue", "red"]

        self._dependency_graph.set_dirty("load")

    def get_regions_option(self, option=None):
        if option is None:
            return self._options["regions"].copy()
        else:
            return self._options["regions"][option]

    def set_regions_options(self, **kwargs):

        for k, v in kwargs.items():
            if k in self._options["regions"]:
                self._options["regions"][k] = v

        self._dependency_graph.set_dirty("load")

    def update_likelihood_options(self, **kwargs):
        for k, v in kwargs.items():
            self._options["min likelihood"][k] = v

        self._dependency_graph.set_dirty("load")

    @property
    def color_target_coordinates(self):
        if self._dependency_graph.is_dirty("load"):
            self.reload()

        return self._color_coordinates

    def reload(self):
        pass


class RaspberryTargetTracker(TargetTracker):
    def __init__(self, filename, config=None):
        super().__init__()
        self._file_info = dict(
            filename=str(filename), fs=25, resolution=[720, 576], starttime=0
        )

        if config is not None:
            self._file_info.update(config)

        if Path(filename).suffix in ".csv":
            self.data_loader = CSVDataLoader(filename, format="raspberry")
        else:
            raise (
                NotImplementedError(
                    "this type of file {0} is not implemented with Raspberry".format(
                        Path(filename).suffix
                    )
                )
            )

        self._tracked_colors = ["diode1", "diode2"]

    def reload(self):

        epoch = self._options["source"]["epoch"]
        self._time = np.arange(epoch[0], epoch[1])

        self._color_coordinates, enabled = self.data_loader.load_data(
            self._options, start=epoch[0], size=epoch[1] - epoch[0]
        )
        self._options["min likelihood"]["enabled"] = enabled
        if self._calib_exist:
            self._color_coordinates = self.transformDiodes(self._color_coordinates)
        self._dependency_graph.set_clean("load")


class DeeplabcutTargetTracker(TargetTracker):
    def __init__(self, filename, config=None):
        super().__init__()
        self._file_info = dict(
            filename=str(filename), fs=25, resolution=[720, 576], starttime=0
        )

        if config is not None:
            self._file_info.update(config)

        if Path(filename).suffix in ".csv":
            self.data_loader = CSVDataLoader(filename)
        elif Path(filename).suffix in [".h5", ".hdf5"]:
            self.data_loader = HDF5DataLoader(filename)
        else:
            raise (
                NotImplementedError(
                    "this type of file {0} is not implemented with Deeplabcut".format(
                        Path(filename).suffix
                    )
                )
            )

        self._tracked_colors = self.data_loader.load_label()

    def reload(self):

        epoch = self._options["source"]["epoch"]
        self._time = np.arange(epoch[0], epoch[1])

        self._color_coordinates, enabled = self.data_loader.load_data(
            self._options, start=epoch[0], size=epoch[1] - epoch[0]
        )
        self._options["min likelihood"]["enabled"] = enabled
        if self._calib_exist:
            self._color_coordinates = self.transformDiodes(self._color_coordinates)
        self._dependency_graph.set_clean("load")


class NlxSingleTargetTracker(TargetTracker):
    def __init__(self, filename: Path):
        super().__init__()
        session = Path(filename).parent
        self._fid = nlx.NlxOpen(str(session.joinpath("VT1.nvt")))
        self._file_info = dict(
            filename=str(filename),
            fs=self._fid.header["SamplingFrequency"],
            intensity=self._fid.header["IntensityThreshold"],
            red=self._fid.header["RedThreshold"],
            green=self._fid.header["GreenThreshold"],
            blue=self._fid.header["BlueThreshold"],
            resolution=self._fid.header["Resolution"],
        )

        if Path(filename).suffix in [".h5", ".hdf5"]:
            self.data_loader = HDF5DataLoader(filename)
        elif Path(filename).suffix in ".nvt":
            self.data_loader = NeuralynxDataLoader(self._fid)
        elif Path(filename).suffix in ".csv":
            self.data_loader = CSVDataLoader(filename)
        else:
            raise (
                NotImplementedError(
                    "this type of file {0} is not implemented with NlxSingleTracker".format(
                        Path(filename).suffix
                    )
                )
            )

        self._tracked_colors = self.data_loader.load_label()

    def set_source(self, epoch):
        super().set_source(epoch)
        from fklab.io.neuralynx import nlx_extract_video_image

        video_image_file = os.path.join(str(next(iter(epoch))), "video_image.png")

        try:
            nlx_extract_video_image(
                os.path.dirname(self._fid.fullpath),
                np.mean(self._options["source"]["epoch"]),
                video_image_file,
            )
        except:
            pass

    def reload(self):
        epoch = self._options["source"]["epoch"]
        self._time = self._load_neuralynx_ts(self._fid, epoch)
        start = int((epoch[0] - self._fid.starttime) * self._file_info["fs"])
        self._color_coordinates, enabled = self.data_loader.load_data(
            self._options, start=start, size=self._time.shape[0]
        )
        self._options["min likelihood"]["enabled"] = enabled
        if self._calib_exist:
            self._color_coordinates = self.transformDiodes(self._color_coordinates)
        self._dependency_graph.set_clean("load")

    def _load_neuralynx_ts(self, fid, epoch):
        if fid is None:
            raise ValueError("No source set.")

        if not epoch is None:
            s1 = fid.timeslice(start=epoch[0], stop=epoch[1])
        else:
            s1 = slice(None)

        return fid.data.time[s1]


class CSVDataLoader:
    def __init__(self, filename, format="deeplabcut"):
        self._filename = filename
        self.dataset = None
        self.format = format

    def load_data(self, options, start=0, size=0):
        if self.dataset is None:
            self.dataset = pd.read_csv(self._filename, skiprows=1)

        file_format = []
        colors = self.load_label()
        if self.format == "deeplabcut":
            deeplabcut = True
            for c in colors:
                file_format.append(
                    [
                        self.dataset.columns[self.dataset.columns.index(c) + 1],
                        self.dataset.columns[self.dataset.columns.index(c) + 2],
                    ]
                )

        elif self.format == "raspberry":
            file_format.append([self.dataset.columns[2], self.dataset.columns[3]])
            file_format.append([self.dataset.columns[4], self.dataset.columns[5]])
            deeplabcut = False
        else:
            raise (
                NotImplementedError(
                    "this source of data is not implemented: " + self.format
                )
            )

        return (
            self._generate_data(self.dataset, file_format, colors, start, size, options),
            deeplabcut,
        )

    def load_label(self):
        if self.dataset is None:
            self.dataset = pd.read_csv(self._filename, skiprows=1)
        if self.format == "deeplabcut":
            return self.dataset.columns[0::3]
        elif self.format == "raspberry":
            return ["diode1", "diode2"]
        else:
            raise (
                NotImplementedError(
                    "this source of data is not implemented: " + self.format
                )
            )

    def _generate_data(
        self, dataset, file_format, colors, start, size, options, likelihood_format=None
    ):

        if options["regions"]["enabled"]:
            include = options["regions"]["include"]
            exclude = options["regions"]["exclude"]
        else:
            include = []
            exclude = []

        out = {}
        for i, c in enumerate(file_format):

            x = dataset[c[0]].values[start : start + size]
            x.shape = (x.size, 1)
            y = dataset[c[1]].values[start : start + size]
            y.shape = (y.size, 1)

            diode = np.concatenate([x, y], axis=1)

            valid = fklab.behavior.preprocessing.check_inclusion(
                diode, include_regions=include, exclude_regions=exclude
            )

            for ind in range(len(valid)):
                if not valid[ind]:
                    diode[ind, 0] = np.nan
                    diode[ind, 1] = np.nan

            if likelihood_format:
                likelihood = dataset[likelihood_format[i]].values[start : start + size]
                diode[likelihood < options["min likelihood"]["likelihood"], 0] = np.nan
                diode[likelihood < options["min likelihood"]["likelihood"], 1] = np.nan

            out.update({colors[i]: diode})

        return out


class HDF5DataLoader(CSVDataLoader):
    def __init__(self, filename):
        super().__init__(filename)

    def load_data(self, options, start=0, size=0):

        if self.dataset is None:
            self.dataset = pd.read_hdf(self._filename)

        data_name = self.dataset.columns[1][0]
        colors = self.load_label()
        file_format = []
        likelihood = []
        for c in colors:
            file_format.append([(data_name, c, "x"), (data_name, c, "y")])
            likelihood.append((data_name, c, "likelihood"))

        return (
            self._generate_data(
                self.dataset,
                file_format,
                colors,
                start,
                size,
                options,
                likelihood_format=likelihood,
            ),
            True,
        )

    def load_label(self):
        if self.dataset is None:
            self.dataset = pd.read_hdf(self._filename)
        labels = []
        for l in self.dataset.columns:
            labels.append(l[1])
        return labels[0::3]


class NeuralynxDataLoader:
    def __init__(self, fid):
        self._fid = fid

    def load_label(self):
        tracked_colors = []
        info = dict(
            intensity=self._fid.header["IntensityThreshold"],
            red=self._fid.header["RedThreshold"],
            green=self._fid.header["GreenThreshold"],
            blue=self._fid.header["BlueThreshold"],
        )

        for k in ("red", "green", "blue", "intensity"):
            if info[k][0] == True or info[k][0] == "1":
                tracked_colors.append(k)

        if len(tracked_colors) < 2:
            return ["blue", "red"]

        return tracked_colors

    def load_data(self, options, **kwargs):

        if self._fid is None:
            raise ValueError("No source set.")

        epoch = options["source"]["epoch"]
        if not epoch is None:
            s1 = self._fid.timeslice(start=epoch[0], stop=epoch[1])
        else:
            s1 = slice(None)

        targets = self._fid.data.targets[s1]
        if options["regions"]["enabled"]:
            include = options["regions"]["include"]
            exclude = options["regions"]["exclude"]
        else:
            include = []
            exclude = []

        return (
            self._generate_data(
                targets, include_regions=include, exclude_regions=exclude
            ),
            False,
        )

    def _generate_data(self, targets, include_regions=None, exclude_regions=None):
        """Derive diode coordinates from Neuralynx .nvt file targets.

        Parameters
        ----------
        targets : NlxVideoPoints object
            targets from Neuralynx .nvt file
        include_regions : sequence of shapes, optional
        exclude_regions : sequence of shapes, optional

        Returns
        -------
        dict
            a dictionary with for each diode color a (n,2) array of x,y
            coordinates. Invalid coordinates are represented by np.nan

        """
        colors = self.load_label()
        nframes = len(targets.x)

        if not all([c in ("red", "green", "blue", "intensity") for c in colors]):
            raise ValueError("Invalid color targets")

        # remaining coordinates that have not yet been fully processed
        remaining = {c: np.arange(nframes) for c in colors}

        # our output dictionary with diode coordinates
        out = {c: np.full((nframes, 2), np.nan) for c in colors}

        # keeps track of which frames have a valid target
        exists = np.arange(nframes)

        for target in range(50):
            exists = exists[np.flatnonzero(targets.x[exists, target] != 0)]
            if len(exists) == 0:
                break

            # check which current targets are within include regions and outside of exclude regions

            valid = fklab.behavior.preprocessing.check_inclusion(
                np.vstack([targets.x[exists, target], targets.y[exists, target]]).T,
                include_regions=include_regions,
                exclude_regions=exclude_regions,
            )

            for c in colors:

                if len(remaining[c]) == 0:
                    continue

                # only focus on frames for which we have not found this color diode yet
                selection = np.logical_and(
                    valid, np.in1d(exists, remaining[c], assume_unique=True)
                )

                # do the target have the right color?
                if c == "red":
                    iscolor = targets.red[exists, target]
                elif c == "green":
                    iscolor = targets.green[exists, target]
                elif c == "blue":
                    iscolor = targets.blue[exists, target]
                elif c == "intensity":
                    iscolor = targets.intensity[exists, target]

                # save the target coordinates
                idx = exists[np.logical_and(selection, iscolor)]

                out[c][idx, 0] = targets.x[idx, target]
                out[c][idx, 1] = targets.y[idx, target]

                # remove frames for which a target was found from the
                # remaining to-be-processed list
                remaining[c] = np.setdiff1d(remaining[c], idx, assume_unique=True)

        return out
