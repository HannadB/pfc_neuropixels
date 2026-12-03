# fklab (bundled copy)

Analysis tools from the Kloosterman lab (NERF, Leuven), author Fabian Kloosterman,
licensed under the GNU General Public License v3.

This is a frozen copy of fklab version 1.11.0, containing only the modules used by this
repository. It is bundled here because the original repository is no longer maintained.
It is not installed as a package: the scripts import it directly when they are run from
the repository root.

`radon/radonc.cp37-win_amd64.pyd` is a prebuilt binary of the Radon transform for Windows
and Python 3.7. On other systems, build it with `python setup.py build_ext --inplace`
(see `setup.py`).
