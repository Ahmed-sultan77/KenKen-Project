"""Data models for the KenKen Puzzle Solver project."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Cage:
    """A group of cells with a target number and an arithmetic operation.

    Convention: a single-cell cage uses "+" with target = the cell value.
    """

    target: int
    operation: str 
    cells: List[Tuple[int, int]]  


@dataclass
class Puzzle:
    """A complete KenKen puzzle (without its solution)."""

    size: int
    cages: List[Cage]


@dataclass
class SolverProgress:
    """One progress update sent from an algorithm to the GUI."""

    event_type: str  
    message: str
    grid: Optional[List[List[Optional[int]]]] = None
    elapsed_time: float = 0.0 
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverResult:
    """The final result returned by an algorithm when it finishes."""

    solved: bool
    grid: Optional[List[List[int]]]
    elapsed_time: float
    statistics: Dict[str, Any]
    message: str