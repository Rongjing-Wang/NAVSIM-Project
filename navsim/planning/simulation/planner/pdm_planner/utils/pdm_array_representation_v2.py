"""Rear-axle to vehicle-centre state conversion for the NAVSIM v2 comfort metrics."""

import numpy as np
import numpy.typing as npt
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums_v2 import PointIndex
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils_v2 import (
    get_acceleration_shifted,
    get_velocity_shifted,
    se2_array_translate_longitudinally,
)


def state_array_to_center_state_array(
    state_array: npt.NDArray[np.float64], vehicle_parameters: VehicleParameters
) -> npt.NDArray[np.float64]:
    """
    Shifts a rear-axle state array to the vehicle centre.
    :param state_array: array of ego states (rear axle), (..., StateIndex.size()) in last dim
    :param vehicle_parameters: parameters of vehicle
    :return: array of ego states at the vehicle centre
    """
    assert state_array.shape[-1] == StateIndex.size()

    center_states = np.zeros(state_array.shape, dtype=np.float64)

    center_states[..., StateIndex.STATE_SE2] = se2_array_translate_longitudinally(
        state_array[..., StateIndex.STATE_SE2], vehicle_parameters.rear_axle_to_center
    )

    displacement = np.zeros((1, 2), dtype=np.float64)
    displacement[..., PointIndex.X] = vehicle_parameters.rear_axle_to_center

    center_states[..., StateIndex.VELOCITY_2D] = get_velocity_shifted(
        displacement,
        state_array[..., StateIndex.VELOCITY_2D],
        state_array[..., StateIndex.ANGULAR_VELOCITY],
    )
    center_states[..., StateIndex.ACCELERATION_2D] = get_acceleration_shifted(
        displacement,
        state_array[..., StateIndex.ACCELERATION_2D],
        state_array[..., StateIndex.ANGULAR_VELOCITY],
        state_array[..., StateIndex.ANGULAR_ACCELERATION],
    )

    center_states[..., StateIndex.STEERING_ANGLE] = state_array[..., StateIndex.STEERING_ANGLE]
    center_states[..., StateIndex.STEERING_RATE] = state_array[..., StateIndex.STEERING_RATE]
    center_states[..., StateIndex.ANGULAR_VELOCITY] = state_array[..., StateIndex.ANGULAR_VELOCITY]
    center_states[..., StateIndex.ANGULAR_ACCELERATION] = state_array[..., StateIndex.ANGULAR_ACCELERATION]

    return center_states
