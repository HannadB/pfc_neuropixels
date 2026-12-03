"""
=======================================
Kilosort (:mod:`fklab.spikes.Kilosort`)
=======================================

.. currentmodule:: fklab.spikes

Utilities for use the output of Kilosort to generate a spike collection

"""
from .spike_collection import *
from .utilities_kilosort import *


__all__ = [s for s in dir() if not s.startswith("_")]
