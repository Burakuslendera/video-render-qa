"""Flight reference solver (C6): ballistic whole-body CoM and constant angular momentum in flight, solved jointly
with the neighbouring stance for a batch of candidates. See ``docs/FLIGHT_SOLVER.md``."""
from .phases import Flight, PhaseError, flights, shift_flags, windows
from .solver import Candidate, FootSpec, SolveError, SolveResult, SolverConfig, solve_batch

__all__ = ["Candidate", "Flight", "FootSpec", "PhaseError", "SolveError", "SolveResult", "SolverConfig", "flights",
           "shift_flags", "solve_batch", "windows"]
# measure (gates), generate (Generator protocol) and sweep (selection) are submodules: physanim.flight.measure etc.
