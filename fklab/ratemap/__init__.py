"""
===============================
Rate map (:mod:`fklab.ratemap`)
===============================

.. currentmodule:: fklab.ratemap

Compute rate map

"""
import fklab.ratemap.histogram_based_rate_map as hist
import fklab.ratemap.kernel_density_based_rate_map as kde
from fklab.ratemap.utilities import compute_variable_at_times
from fklab.ratemap.utilities import egocentric_coordinates

__all__ = [s for s in dir() if not s.startswith("_")]
