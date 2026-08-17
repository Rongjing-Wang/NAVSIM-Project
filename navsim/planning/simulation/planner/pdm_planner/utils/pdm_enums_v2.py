"""NAVSIM v2 (EPDMS) metric indices.

Kept separate from ``pdm_enums`` because ``len(MultiMetricIndex)`` and
``len(WeightedMetricIndex)`` size the v1 scorer's metric arrays -- adding members
to the v1 enums would silently reshape the v1 score.
"""

from enum import IntEnum


class PointIndex(IntEnum):
    """Index mapping for (x,y) arrays."""

    X = 0
    Y = 1


class MultiMetricIndexV2(IntEnum):
    """Index mapping for multiplicative metrics of EPDMS."""

    NO_COLLISION = 0
    DRIVABLE_AREA = 1
    TRAFFIC_LIGHT_COMPLIANCE = 2
    DRIVING_DIRECTION = 3


class WeightedMetricIndexV2(IntEnum):
    """Index mapping for weighted metrics of EPDMS."""

    PROGRESS = 0
    TTC = 1
    LANE_KEEPING = 2
    HISTORY_COMFORT = 3
    TWO_FRAME_EXTENDED_COMFORT = 4
