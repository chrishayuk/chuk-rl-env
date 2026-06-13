"""chuk-fleet-envs — grounded MCP tool-use environments on chuk-gym-core.

`MCPToolEnv` (base, D11) + `GeocoderEnv` (first env, ported onto it), built on the real
`chuk_gym_core` schemas and `chuk_fleet_harness` pinning.
"""

from .base import Action, Answer, MCPToolEnv, ToolCall
from .geocoder import GAZETTEER, FakeGeocoderBridge, GeocoderEnv
from .physics import FakePhysicsBridge, PhysicsEnv, parse_L_g, pendulum_period
from .solver import (
    FakeSolverBridge,
    SolverEnv,
    greedy_assignment,
    optimal_assignment,
)

__all__ = [
    "MCPToolEnv",
    "ToolCall",
    "Answer",
    "Action",
    "GeocoderEnv",
    "FakeGeocoderBridge",
    "GAZETTEER",
    "PhysicsEnv",
    "FakePhysicsBridge",
    "pendulum_period",
    "parse_L_g",
    "SolverEnv",
    "FakeSolverBridge",
    "optimal_assignment",
    "greedy_assignment",
]
