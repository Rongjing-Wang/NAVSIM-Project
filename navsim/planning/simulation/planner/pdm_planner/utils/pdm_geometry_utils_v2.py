"""Rigid-body helpers required by the NAVSIM v2 comfort metrics.

v2 evaluates acceleration/jerk at the vehicle centre while the simulator reports
states at the rear axle, so the v2 comfort path needs these shift terms. Nothing
in the v1 scoring path uses them.
"""

from typing import List

import numpy as np
import numpy.typing as npt
from nuplan.common.actor_state.state_representation import StateSE2

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import SE2Index
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums_v2 import PointIndex


def convert_absolute_to_relative_point_array(
    origin: StateSE2, point_array: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """
    Converts a point array from global to relative coordinates.
    :param origin: origin pose of relative coords system
    :param point_array: array of points with (x,y) in last dim
    :return: points coords array in relative coordinates
    """
    assert len(PointIndex) == point_array.shape[-1]

    theta = -origin.heading
    origin_array = np.array([[origin.x, origin.y, origin.heading]], dtype=np.float64)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    points_rel = point_array - origin_array[..., :2]
    points_rel[..., :2] = points_rel[..., :2] @ R.T

    return points_rel


def se2_array_translate_longitudinally(se2_array: npt.NDArray[np.float64], distance: float) -> npt.NDArray[np.float64]:
    """
    Translates an SE2 array along the heading axis by distance.
    :param se2_array: array of SE2 states with (x,y,θ) in last dim
    :param distance: distance to translate [m]
    :return: Translated SE2 coords array.
    """
    assert se2_array.shape[-1] == len(SE2Index)

    translate_se2 = np.zeros(se2_array.shape, dtype=np.float64)
    translate_se2[..., SE2Index.X] = se2_array[..., SE2Index.X] + np.cos(se2_array[..., SE2Index.HEADING]) * distance
    translate_se2[..., SE2Index.Y] = se2_array[..., SE2Index.Y] + np.sin(se2_array[..., SE2Index.HEADING]) * distance
    translate_se2[..., SE2Index.HEADING] = se2_array[..., SE2Index.HEADING]

    return translate_se2


def get_velocity_shifted(
    displacement: npt.NDArray[np.float64],
    ref_velocity_2d: npt.NDArray[np.float64],
    ref_angular_vel: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Computes the velocity at a query point on the same planar rigid body as a reference point.
    :param displacement: [m] The displacement vector from the reference to the query point
    :param ref_velocity_2d: [m/s] The velocity vector at the reference point
    :param ref_angular_vel: [rad/s] The angular velocity of the body around the vertical axis
    :return: [m/s] The velocity vector at the given displacement.
    """
    assert displacement.shape[-1] == len(PointIndex)
    assert ref_velocity_2d.shape[-1] == len(PointIndex)
    assert ref_velocity_2d.shape[:-1] == ref_angular_vel.shape

    velocity_shift_term = np.zeros(ref_velocity_2d.shape, dtype=ref_velocity_2d.dtype)
    velocity_shift_term[..., PointIndex.X] = -displacement[..., PointIndex.Y] * ref_angular_vel
    velocity_shift_term[..., PointIndex.Y] = displacement[..., PointIndex.X] * ref_angular_vel

    return ref_velocity_2d + velocity_shift_term


def get_acceleration_shifted(
    displacement: npt.NDArray[np.float64],
    ref_accel_2d: npt.NDArray[np.float64],
    ref_angular_vel: npt.NDArray[np.float64],
    ref_angular_accel: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Computes the acceleration at a query point on the same planar rigid body as a reference point.
    :param displacement: [m] The displacement vector from the reference to the query point
    :param ref_accel_2d: [m/s^2] The acceleration vector at the reference point
    :param ref_angular_vel: [rad/s] The angular velocity of the body around the vertical axis
    :param ref_angular_accel: [rad/s^2] The angular acceleration of the body around the vertical axis
    :return: [m/s^2] The acceleration vector at the given displacement.
    """
    assert displacement.shape[-1] == len(PointIndex)
    assert ref_accel_2d.shape[-1] == len(PointIndex)
    assert ref_accel_2d.shape[:-1] == ref_angular_vel.shape
    assert ref_accel_2d.shape[:-1] == ref_angular_accel.shape

    centripetal_acceleration_term = displacement * ref_angular_vel[..., None] ** 2
    angular_acceleration_term = displacement * ref_angular_accel[..., None]

    return ref_accel_2d + centripetal_acceleration_term + angular_acceleration_term


__all__: List[str] = [
    "convert_absolute_to_relative_point_array",
    "se2_array_translate_longitudinally",
    "get_velocity_shifted",
    "get_acceleration_shifted",
]
