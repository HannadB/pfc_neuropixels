"""
==============================================================
Behavioral task analysis (:mod:`fklab.behavior.task_analysis`)
==============================================================

.. currentmodule:: fklab.behavior.task_analysis

Utilities to analyze behavior.

"""
from fklab.version._internal_version._version import __version__

__all__ = [
    "detect_roi_visit",
    "detect_visit_sequence",
    "detect_trajectories",
    "detect_task_patterns",
]

import string

try:
    import regex
except ImportError:
    raise ImportError(
        "Could not import regex module. Please install using `pip install regex`"
    )

import numpy as np
import fklab.segments as seg


def detect_roi_visit(t, xy, roi, distance_buffer=None, time_buffer=None):
    """Detect visits to region of interest.

    Parameters
    ----------
    t : 1d array
        time vector
    xy : (n,2) array
        x,y coordinates
    roi : shape-like
        region of interest
    distance_buffer : float, optional
        distance to the roi outline that defines a buffer zone that the
        animal has to exit before a visit to roi is registered.
    time_buffer : float, optional
        maximum time between two visits that is still counted as a
        single visit.

    Returns
    -------
    seg : Segment
        list of region of interest entry and exits times.
    """
    # find entry/exit times for all visits to roi
    in_roi = roi.contains(xy)
    seg_in = seg.Segment.fromlogical(in_roi, x=t)

    if not distance_buffer is None and distance_buffer > 0:
        # find all entry/exit times for visits to buffer around roi
        near_roi = roi.point2path(xy)[1] < distance_buffer
        seg_near = seg.Segment.fromlogical(near_roi, x=t)

        # find which roi visits belong to which buffer visit
        idx = seg_near.contains(seg_in.start)[2]

        # combine all roi visits within every buffer visit
        a = seg_in.asarray()
        seg_in = seg.Segment(
            [[a[first, 0], a[last, 1]] for first, last in idx if first >= 0]
        )

    if not time_buffer is None and time_buffer > 0:
        # join visits that are close in time
        seg_in.ijoin(gap=time_buffer)

    return seg_in


def detect_visit_sequence(t, xy, rois={}, **kwargs):
    """Detect sequences of visits to multiple regions of interest.

    Parameters
    ----------
    t : (n,) array
        time vector
    xy : (n,2) array
        x,y coordinates
    rois : dict of shapes
        dictionary of named regions of interest
    \*\*kwargs : optional arguments for detect_roi_visit

    Returns
    -------
    visits : dict of segments
        entry/exit times for visits to each roi
    visit_sequence : segments
        sorted entry/exit times for all visits combined
    roi_sequence : list of str
        list of roi names that were visited in sequence
    """
    # find all entry/exit times of visits to each of the rois
    visits = {}
    for key, val in rois.items():
        visits[key] = detect_roi_visit(t, xy, val, **kwargs)

    # associate the roi name with every visit
    data = [[val, [key] * len(val)] for key, val in visits.items()]

    # concatenate all entry/exit times
    visit_sequence = seg.Segment(
        seg.segment_concatenate(*[first for first, second in data])
    )
    # concatenate corresponding roi names
    roi_sequence = sum([second for first, second in data], [])

    # sort visits according to start time
    idx = visit_sequence.argsort()
    roi_sequence = [roi_sequence[x] for x in idx]
    visit_sequence = visit_sequence[idx]

    return visits, visit_sequence, roi_sequence


def detect_trajectories(
    t,
    xy,
    include_regions=[],
    exclude_regions=[],
    ordered=False,
    revisit=False,
    revisit_start=False,
    revisit_end=False,
    **kwargs
):
    """Detect trajectories pasing through regions of interest.

    All trajectories are detected that start in the first include
    region, end in the last include region and pass through the
    remaining include regions. When only a single include region
    is provided, then it serves as both the start and end region.

    If exclude regions are provided, then trajectories that pass
    through these regions are culled.

    Parameters
    ----------
    t : (n,) array
        time vector
    xy : (n,2) array
        x,y coordinates
    include_regions : sequence of shapes, optional
    exclude_regions : sequence of shapes, optional
    ordered : bool, optional
        requires that all include regions between start and end regions
        are visited in the listed order
    revisit : bool, optional
        allows revists to the same region
    revisit_start : bool, optional
        allows revisits to the start region
    revisit_end : bool, optional
        allows revisits to the end region
    \*\*kwargs : optional parameters for detect_roi_visit

    Returns
    -------
    trajectories : segments
        start/end times for all trajectories that pass through the include regions and avoid the exclude regions.
    """
    if not isinstance(include_regions, (tuple, list)):
        include_regions = [include_regions]

    if not isinstance(exclude_regions, (tuple, list)):
        exclude_regions = [exclude_regions]

    if len(include_regions) == 0:
        raise ValueError("Need at least one include region")

    # construct trajectories from exit/entry times of the first and last
    # include region
    in_roi_start = detect_roi_visit(t, xy, include_regions[0], **kwargs)
    in_roi_end = detect_roi_visit(t, xy, include_regions[-1], **kwargs)

    trajectories = seg.Segment.fromevents(
        in_roi_start.stop,
        in_roi_end.start,
        greedyStart=revisit_start,
        greedyStop=revisit_end,
    )

    selection = np.ones(len(trajectories), dtype=np.bool)

    for k, traj in enumerate(trajectories.asindex(t)):
        # check if trajectories avoid all exclude regions
        for roi in exclude_regions:
            if np.any(roi.contains(xy[traj[0] : traj[1] + 1, :])):
                selection[k] = False
                break

    trajectories = trajectories[selection]
    selection = np.ones(len(trajectories), dtype=np.bool)

    for k, traj in enumerate(trajectories.asindex(t)):

        valid = np.zeros(traj[1] - traj[0] + 1)

        # check if trajectories pass through all include regions
        for r, roi in enumerate(include_regions[1:-1]):
            in_roi = roi.contains(xy[traj[0] : traj[1] + 1, :])

            if not np.any(in_roi):
                selection[k] = False
                break

            # keep track of the ROI at each point in the trajectory
            valid[in_roi] = r + 1

        # check if visits to include regions are in order
        if selection[k] and ordered:
            selection[k] = np.all(np.diff(valid[valid > 0]) >= 0)

        if selection[k] and not revisit:
            visits = valid[
                np.flatnonzero(np.diff(np.pad(valid, (1, 0), constant_values=0)) > 0)
            ]

            selection[k] = len(np.unique(visits)) == len(visits)

    trajectories = trajectories[selection]

    return trajectories


# tasks is a dictionary of rules/patterns for often used behavioral paradigms.
# for each task a dictionary with outcomes (a list of trial outcome labels) and
# patterns has to be specified. The patterns are dictionaries of regular expressions
# in which outcomes need to be in curly braces (this will make sure that we can
# perform string formatting to replace the outcome labels with the encoded
# single symbol outcomes later.

# For each pattern you need to specify a list of regular expressions.
# The regular expressions should be constructed such that the
# last match corresponds to the trial of interest.

# Below, for the fan maze, patterns are defined for detecting certain trial
# types and for correct trials. As an example: for outbound_trials the pattern
# will match each trial where the animal is in the reference arm and has visited
# a choice arm before. For outbound_success, the pattern detects all outbound_trials
# for which the future response is correct.

# When constructing regular expressions, match a single trial only and use
# look-behind and look-ahead constructs to match the patterns before and
# after the matching trial. Also beware of possible overlapping sequences
# and use non-greedy operators when needed. For example the following pattern
# (?<={choice1}[^{choice1}{choice2}]*?){reference}(?=.) for choice2 trials
# has a look-behind part (?<= ... ) that matches choice1 followed by any
# number of outcomes that are NOT choice1 or choice2 (i.e. [^ ... ]) in a
# non-greedy fashion (i.e. *? ). The non-greedy search is important, because
# it allows for overlapping patterns (e.g. if there is a revisit, such as in
# choice1-reference-reference-choice2, where both visits to the reference arm
# should be considered valid choice2 trials.
# After the look-behind part, the above example pattern matches the actual
# trial of interest (reference), followed by a look-ahead part (?=.) that
# makes sure that we do not perform a partial match at the end of the sequence
# (i.e. there always needs to be an outcome for every trial).

# Incomplete patterns are the beginning of a session are not considered
# (e.g. on the fan maze, the first visit to an arm after being put on the maze
# is not considered a success/failure).

tasks = {
    "continuous-alternation-4arm-maze": {
        "description": "Continuous alternation between two choice arms and a reference arm on a four arm maze in which "
        "one unbaited arm is never rewarded",
        "outcomes": ["reference", "choice1", "unbaited", "choice2"],
        "patterns": dict(
            # inbound trials: the animal is currently NOT in the reference arm
            # successful inbound trial: the animal is currently NOT in the
            # reference arm and will visit the reference arm next.
            inbound_trials=[r"[^{reference}](?=.)"],
            inbound_success=[r"[^{reference}](?={reference})"],
            # outbound trials: the animal is currently in the reference arm
            # and had previously visited one of the choice arms
            # successful outbound trial: the animal is currently in the
            # reference arm, has previously visited one of the choice arms,
            # and will visit the other choice arm next.
            outbound_trials=[
                r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?=.)",
                r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?=.)",
            ],
            outbound_success=[
                r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?={choice1})",
                r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?={choice2})",
            ],
            # revisit trials: the animal is currently in one of the 4 arms
            # and will leave and come back to the same arm, without visiting
            # any of the other reward sites.
            revisit_trials=[
                r"{reference}(?={reference})",
                r"{choice1}(?={choice1})",
                r"{choice2}(?={choice2})",
                r"{unbaited}(?={unbaited})",
            ],
            # choice trials: similar to outbound trials, but specific to
            # one of the choices
            choice1_trials=[r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?=.)"],
            choice1_success=[
                r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?={choice1})"
            ],
            choice2_trials=[r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?=.)"],
            choice2_success=[
                r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?={choice2})"
            ],
            # avoidance trials: the animal is currently NOT in the unbaited arm
            # failed avoidance: the animal is currently NOT in the unbaited arm
            # and will visit the unbaited arm next
            avoid_trials=[r"[^{unbaited}](?=.)"],
            avoid_failure=[r"[^{unbaited}](?={unbaited})"],
            # full alternation trials without repeat visits
            alternation_trials=[
                r"(?<={reference}{choice1}{reference}){choice2}",
                r"(?<={reference}{choice2}{reference}){choice1}",
                r"(?<={choice1}{reference}{choice2}){reference}",
                r"(?<={choice2}{reference}{choice1}){reference}",
            ],
        ),
    },
    "continuous-alternation-3arm-maze": {
        "description": "Continuous alternation between two choice arms and a reference arm on a three arm maze",
        "outcomes": ["reference", "choice1", "choice2"],
        "patterns": dict(
            # inbound trials: the animal is currently NOT in the reference arm
            # successful inbound trial: the animal is currently NOT in the
            # reference arm and will visit the reference arm next.
            inbound_trials=[r"[^{reference}](?=.)"],
            inbound_success=[r"[^{reference}](?={reference})"],
            # outbound trials: the animal is currently in the reference arm
            # and had previously visited one of the choice arms
            # successful outbound trial: the animal is currently in the
            # reference arm, has previously visited one of the choice arms,
            # and will visit the other choice arm next.
            outbound_trials=[
                r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?=.)",
                r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?=.)",
            ],
            outbound_success=[
                r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?={choice1})",
                r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?={choice2})",
            ],
            # revisit trials: the animal is currently in one of the 4 arms
            # and will leave and come back to the same arm, without visiting
            # any of the other reward sites.
            revisit_trials=[
                r"{reference}(?={reference})",
                r"{choice1}(?={choice1})",
                r"{choice2}(?={choice2})",
            ],
            # choice trials: similar to outbound trials, but specific to
            # one of the choices
            choice1_trials=[r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?=.)"],
            choice1_success=[
                r"(?<={choice2}[^{choice1}{choice2}]*?){reference}(?={choice1})"
            ],
            choice2_trials=[r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?=.)"],
            choice2_success=[
                r"(?<={choice1}[^{choice1}{choice2}]*?){reference}(?={choice2})"
            ],
            # full alternation trials without repeat visits
            alternation_trials=[
                r"(?<={reference}{choice1}{reference}){choice2}",
                r"(?<={reference}{choice2}{reference}){choice1}",
                r"(?<={choice1}{reference}{choice2}){reference}",
                r"(?<={choice2}{reference}{choice1}){reference}",
            ],
                    
            # circular trials
            circular_trials=[
                r"{reference}{choice1}{choice2}{reference}",
                r"{reference}{choice2}{choice1}{reference}",
                r"{choice1}{reference}{choice2}{choice1}",
                r"{choice1}{choice2}{reference}{choice1}",
                r"{choice2}{reference}{choice1}{choice2}",
                r"{choice2}{choice1}{reference}{choice2}",
            ],

#           # back_and_forth_trials
#            back_and_forth_trials=[
#                r"(.)((?!\1).)\1\2"
#            ],
            # the patterns below are equivalent to the more concise
            # (but harder for humans to read) pattern above
            back_and_forth_trials=[
                r"{reference}{choice1}{reference}{choice1}",
                r"{reference}{choice2}{reference}{choice2}",
                r"{choice1}{reference}{choice1}{reference}",
                r"{choice2}{reference}{choice2}{reference}",
                r"{choice1}{choice2}{choice1}{choice2}",
                r"{choice2}{choice1}{choice2}{choice1}",
            ],
        ),
    },
    "continuous-sequence-4arm-maze": {
        "description": "Continuous pattern to follow between four equivalent arms, there is no starting arm",
        "outcomes": ["choice1", "choice2", "choice3", "choice4"],
        "patterns": dict(
            # full sequence trials without repeat visits
            sequence_trials=[
                r"(?<={choice1}{choice2}{choice3}{choice4}){choice1}",
                r"(?<={choice2}{choice3}{choice4}{choice1}){choice2}",
                r"(?<={choice3}{choice4}{choice1}{choice2}){choice3}",
                r"(?<={choice4}{choice1}{choice2}{choice3}){choice4}",
            ],
            # choice 1 trials: trials where the animal is in the choice 1 arm and moves to any other arm
            # succesful choice 1 trials: after a visit to choice1 arm the animal should visit the choice2 arm
            choice1_trials=[r"{choice1}(?=.)"],
            choice1_success=[r"{choice1}(?={choice2})"],
            # choice 2 trials: trials where the animal is in the choice 2 arm and moves to any other arm
            # succesful choice 2 trials: after a visit to choice1 arm the animal should visit the choice3 arm
            choice2_trials=[r"{choice2}(?=.)"],
            choice2_success=[r"{choice2}(?={choice3})"],
            # choice 3 trials: trials where the animal is in the choice 3 arm and moves to any other arm
            # succesful choice 3 trials: after a visit to choice1 arm the animal should visit the choice4 arm
            choice3_trials=[r"{choice3}(?=.)"],
            choice3_success=[r"{choice3}(?={choice4})"],
            # choice 4 trials: trials where the animal is in the choice 4 arm and moves to any other arm
            # succesful choice 4 trials: after a visit to choice1 arm the animal should visit the choice1 arm
            choice4_trials=[r"{choice4}(?=.)"],
            choice4_success=[r"{choice4}(?={choice1})"],
            # choice1 alternation trials: similar to choice1 trials but now the visit to choice1 was correct,
            # meaning the animal previously visited choice 4
            choice1_seq3_trials=[r"(?<={choice4}){choice1}(?=.)"],
            choice1_seq3_success=[r"(?<={choice4}){choice1}(?={choice2})"],
            # choice2 alternation trials: similar to choice2 trials but now the visit to choice2 was correct,
            # meaning the animal previously visited choice 1
            choice2_seq3_trials=[r"(?<={choice1}){choice2}(?=.)"],
            choice2_seq3_success=[r"(?<={choice1}){choice2}(?={choice3})"],
            # choice3 alternation trials: similar to choice3 trials but now the visit to choice3 was correct,
            # meaning the animal previously visited choice 2
            choice3_seq3_trials=[r"(?<={choice2}){choice3}(?=.)"],
            choice3_seq3_success=[r"(?<={choice2}){choice3}(?={choice4})"],
            # choice4 alternation trials: similar to choice4 trials but now the visit to choice4 was correct,
            # meaning the animal previously visited choice 3
            choice4_seq3_trials=[r"(?<={choice3}){choice4}(?=.)"],
            choice4_seq3_success=[r"(?<={choice3}){choice4}(?={choice1})"],
            # sequence 2 trials : a visit from one arm to any other arm
            # succesful sequence 2 trials : a correct visit form one arm to the other
            sequence_2_trials=[r".(?=.)"],
            sequence_2_success=[
                r"{choice1}(?={choice2})",
                r"{choice2}(?={choice3})",
                r"{choice3}(?={choice4})",
                r"{choice4}(?={choice1})",
            ],
            # sequence 3 trials :the visit to your current arm was correct, then a visit to any other arm
            # succesful sequence 3 trials : the visit to your current arm was correct,, then a correct visit form one arm to the other
            sequence_3_trials=[
                r"(?<={choice4}){choice1}(?=.)",
                r"(?<={choice1}){choice2}(?=.)",
                r"(?<={choice2}){choice3}(?=.)",
                r"(?<={choice3}){choice4}(?=.)",
            ],
            sequence_3_success=[
                r"(?<={choice4}){choice1}(?={choice2})",
                r"(?<={choice1}){choice2}(?={choice3})",
                r"(?<={choice2}){choice3}(?={choice4})",
                r"(?<={choice3}){choice4}(?={choice1})",
            ],
            # revisit trials: the animal is currently in one of the 4 arms
            # and will leave and come back to the same arm, without visiting
            # any of the other reward sites.
            revisit_trials=[r"([{choice1}{choice2}{choice3}{choice4}])(?=\1)"],
        ),
    },
}

# define aliases
tasks["fan-maze"] = tasks["continuous-alternation-4arm-maze"]
tasks["w-maze"] = tasks["continuous-alternation-3arm-maze"]
tasks["e-maze"] = tasks["continuous-alternation-3arm-maze"]
tasks["sequence4"] = tasks["continuous-sequence-4arm-maze"]


def detect_task_patterns(trials, task, outcomes=None):
    """Detect patterns in behavioral task performance.

    Parameters
    ----------
    trials : list of str
        sequence of trial outcomes
    task : dict
        task rules and default outcome labels
    outcomes : dict, optional
        custom outcome labels

    Returns
    -------
    dict
        for every task rule, a list of trials that match the pattern.
        Only the last trial of the rule is included.

    Examples
    --------
    >>> trials = ['middle','left','middle','right']
    >>> task = tasks['wmaze']                          # import from fklab.behavior.task_analysis
    >>> outcomes = dict(reference='middle',choice1='left',choice2='right')
    >>> detect_task_patterns( trials, task, outcomes )
    """
    # build list of single symbol codes
    codes = list(string.ascii_lowercase + string.ascii_uppercase)

    # check custom outcome labels
    outcome_labels = {k: k for k in task["outcomes"]}

    if not outcomes is None:
        if not all([k in outcome_labels for k in outcomes]):
            raise ValueError("Unknown outcomes")
        outcome_labels.update(outcomes)

    # encode outcomes
    noutcomes = len(task["outcomes"])
    encoding = {k: c for k, c in zip(list(outcome_labels.values()), codes[0:noutcomes])}

    # encode the trials and custom outcome labels
    encoded_trials = [encoding[x] for x in trials]
    encoded_trials = "".join(encoded_trials)

    encoded_outcome_labels = {k: encoding[v] for k, v in outcome_labels.items()}
    out = {}

    for key, value in task["patterns"].items():
        out[key] = set()
        for pattern in value:
            # format the pattern with the encoded outcomes
            formatted_pattern = pattern.format(**encoded_outcome_labels)
            # find all instances of the pattern
            out[key] = out[key].union(
                [
                    k.end() - 1
                    for k in regex.finditer(
                        formatted_pattern, encoded_trials, overlapped=True, flags=regex.V1
                    )
                ]
            )

        out[key] = sorted(list(out[key]))

    return out
