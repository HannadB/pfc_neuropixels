# Behavior

# Target Tracker

TargetTracker set the computation and the options as parent of class
taking care of the loading data.

NlxSimpleTargetTracker is loading data from neuralynx files + optionally if specified
in the info.yaml (datafile key), position data from  deeplabcut.

DeeplabcutTargetTracker is loading data directly from deeplabcut, the rest of the data obtained normally
from Neuralynx files can be given via a config_traker.yaml file and/or for data not given, a default value is set.

The Tracker is based on two modules :
- the fklab.computation_dependency_tree.core to create dependency graph between options/parameters
    * when changing options, set the graph branch related to it as dirty
    * if dirty, run the computation then set it as clean

    There is 4 nodes :
    * load  -> set to dirty for reload the data
    * correct -> set to dirty for recompute corrected positions
    * behavior -> set to dirty for recompute mean position, velocity and head direction
    * validity -> set to dirty for recompute validity of the data on each diode

    This nodes chained by two computation chains:
    - load -> correct -> behavior
    - load -> validity

- the fklab.behavior.preprocessing for computing the data
