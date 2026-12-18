#  Copyright (C) 2026 Max Morris and other Einstein Engine contributors.
#
#  This file is part of the Einstein Engine (EinsteinEngine).
#
#  EinsteinEngine is free software: you can redistribute it and/or modify
#  it under the terms of the GNU Affero General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  EinsteinEngine is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU Affero General Public License for more details.
#
#  You should have received a copy of the GNU Affero General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Mapping, Optional

from sympy import Symbol

from EinsteinEngine.emit.ccl.schedule.schedule_tree import IntentRegion
from EinsteinEngine.frontend.definitions import stencil

if TYPE_CHECKING:
    from EinsteinEngine.intermediate.eqnlist import EqnList

# Names that are never grid variables: coordinates, time, and the grid spacings (and their inverses).
NON_GRID_VARIABLE_NAMES: frozenset[str] = frozenset({'t', 'x', 'y', 'z', 'DXI', 'DYI', 'DZI', 'DX', 'DY', 'DZ', 'DT'})


def may_be_grid_variable(sym: Symbol) -> bool:
    return str(sym).replace("'", "") not in NON_GRID_VARIABLE_NAMES


@dataclass(frozen=True)
class LoopRegion:
    region: Optional[IntentRegion]  # None if it cannot be inferred because the candidate regions conflict
    writes_grid_vars: bool  # True iff the region was inferred from written grid variables
    from_mixed_reads: bool = False  # True iff Interior was inferred from reads that mix Everywhere and Interior
    from_tile_temps: bool = False  # True iff the region was intersected with the regions of tile temps read by the loop


def covers(outer: IntentRegion, inner: IntentRegion) -> bool:
    """True iff every point of `inner` is a point of `outer`."""
    return outer is inner or outer is IntentRegion.Everywhere


def common_region(r1: Optional[IntentRegion], r2: Optional[IntentRegion]) -> Optional[IntentRegion]:
    """The points shared by both regions, or None if they share none or either is None."""
    if r1 is None or r2 is None:
        return None
    if covers(r1, r2):
        return r2
    if covers(r2, r1):
        return r1
    return None


def infer_loop_region(eqn_list: EqnList,
                      is_grid_var: Callable[[Symbol], bool],
                      tile_temp_regions: Optional[Mapping[Symbol, IntentRegion]] = None) -> LoopRegion:
    """
    A loop runs over the common write region of the grid variables written by the loop. One that writes none runs
    Everywhere if it reads none, else over the Interior if it applies a stencil with a nonzero offset, else over the
    read region of the grid variables read by the loop (Interior for mixed Everywhere and Interior reads).

    A tile temp holds valid values only where the loop that writes it runs. `tile_temp_regions` maps each tile temp
    read by the loop to the region of the loop that wrote it. A loop that writes no grid variables runs only where
    all of them are valid. Checking a loop that writes grid variables against them is up to the caller.
    """
    writes = frozenset(region for sym, region in eqn_list.write_decls.items() if is_grid_var(sym))
    reads = frozenset(region for sym, region in eqn_list.read_decls.items() if is_grid_var(sym))

    if len(writes) > 0:
        return LoopRegion(next(iter(writes)) if len(writes) == 1 else None, True)

    inferred = LoopRegion(IntentRegion.Everywhere, False) if len(reads) == 0 else _infer_from_reads(eqn_list, reads)
    if not tile_temp_regions or inferred.region is None:
        return inferred

    region: Optional[IntentRegion] = inferred.region
    for temp_region in tile_temp_regions.values():
        region = common_region(region, temp_region)
    return replace(inferred, region=region, from_tile_temps=True)


def _infer_from_reads(eqn_list: EqnList, reads: frozenset[IntentRegion]) -> LoopRegion:
    for rhs in eqn_list.eqns.values():
        for sten in rhs.find(stencil):  # type: ignore[no-untyped-call]
            if sten.args[1] != 0 or sten.args[2] != 0 or sten.args[3] != 0:
                return LoopRegion(IntentRegion.Interior, False)

    if len(reads) == 1:
        return LoopRegion(next(iter(reads)), False)
    if reads == {IntentRegion.Everywhere, IntentRegion.Interior}:
        return LoopRegion(IntentRegion.Interior, False, from_mixed_reads=True)
    return LoopRegion(None, False)
