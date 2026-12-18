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

"""
Tests for loop region inference (EinsteinEngine.intermediate.loop_region) as seen by the generators: a loop that writes
no grid variables must not run wider than the loops that wrote the tile temps that it reads.
Run as a plain script.
"""

import re
from typing import Any, Callable

from sympy import Expr, Symbol

from EinsteinEngine import *
from EinsteinEngine.emit.ccl.schedule.schedule_tree import IntentRegion
from EinsteinEngine.emit.code.cpp_carpetx.cpp_carpetx_visitor import CppVisitor
from EinsteinEngine.emit.code.f90.f90_visitor import F90Visitor
from EinsteinEngine.frontend.dsl.cactus.cactus_frontend import ScheduleBin, ThornDef
from EinsteinEngine.generators.cpp_carpetx_generator import CppCarpetXGenerator
from EinsteinEngine.generators.generator_exception import GeneratorException
from EinsteinEngine.generators.vanilla_f90_generator import VanillaF90Generator
from EinsteinEngine.intermediate.loop_region import common_region, covers

# The RHS of the tile temp T in terms of the grid variable u and the coordinate x
Producer = Callable[[Expr, Symbol], Expr]

# The loops of a function, each a list of (LHS name, RHS) given the declared symbols by name and the coordinate x
Loops = Callable[[dict[str, Expr], Symbol], list[list[tuple[str, Expr]]]]

NAMES = ["u", "v", "P", "R", "S", "T"]  # u and v are grid variables; the others become tile temps

INTERIOR, EVERYWHERE = IntentRegion.Interior, IntentRegion.Everywhere


def reads_grid_var(u: Expr, x: Symbol) -> Expr:
    rhs: Expr = u * u + 1  # Reads u over the Interior, so the loop runs over the Interior
    return rhs


def reads_coords_only(u: Expr, x: Symbol) -> Expr:
    rhs: Expr = x * x + 1  # Reads no grid variables, so the loop runs Everywhere
    return rhs


def three_loops(producer: Producer) -> Loops:
    """Loop 0 writes the tile temp T, loop 1 computes the tile temp S from T alone, and loop 2 writes the grid variable v."""
    return lambda d, x: [[("T", producer(d["u"], x))], [("S", d["T"] * d["T"] + 2)], [("v", d["S"] * d["u"])]]


def add_loops(fn: Any, d: dict[str, Expr], loops: list[list[tuple[str, Expr]]]) -> None:
    for loop_idx, loop in enumerate(loops):
        if loop_idx > 0:
            fn.split_loop()
        for lhs, rhs in loop:
            fn.add_eqn(d[lhs], rhs)


def f90_module(loops: Loops) -> VanillaF90Module:
    m = VanillaF90Module("loop_regions")
    fn = m.create_function("rhs")
    d: dict[str, Expr] = {n: m.decl(n, []) for n in NAMES}
    x, _, _ = m.mk_coords()
    add_loops(fn, d, loops(d, x))
    m.bake()
    return m


def f90_regions(loops: Loops) -> list[IntentRegion]:
    """The region of each loop of the code generated from `f90_module`."""
    code = F90Visitor().visit(VanillaF90Generator(f90_module(loops)).generate_submodule_code("rhs"))
    return [{"(ngz + 1), (nz - ngz)": INTERIOR, "1, nz": EVERYWHERE}[b] for b in re.findall(r"DO k = (.*?)\s*$", code, re.M)]


def cpp_regions(loops: Loops) -> list[IntentRegion]:
    """The region of each loop of the same function, generated for CarpetX."""
    gf = ThornDef("TestLoopRegion", "LoopRegion")
    d: dict[str, Expr] = {n: gf.decl(n, [], centering=Centering.VVV) for n in NAMES}
    x, _, _ = gf.mk_coords()
    fn = gf.create_function("rhs", ScheduleBin.Evolve)
    add_loops(fn, d, loops(d, x))
    gf.bake()

    gen = CppCarpetXGenerator(gf)
    code = CppVisitor(gen).visit(gen.generate_function_code("rhs"))
    return [{"int": INTERIOR, "all": EVERYWHERE}[r] for r in re.findall(r"\bloop_(int|all)_device\b", code)]


def regions(loops: Loops) -> list[IntentRegion]:
    """The region of each loop, which must be the same for both generators."""
    f90 = f90_regions(loops)
    assert cpp_regions(loops) == f90
    return f90


def test_tile_temps_from_interior() -> None:
    """Loop 1 reads only tile temps written over the Interior, so it runs over the Interior, not Everywhere."""
    assert regions(three_loops(reads_grid_var)) == [INTERIOR, INTERIOR, INTERIOR]


def test_tile_temps_from_everywhere() -> None:
    """Loop 1 reads only tile temps written Everywhere, so it still runs Everywhere."""
    assert regions(three_loops(reads_coords_only)) == [EVERYWHERE, EVERYWHERE, INTERIOR]


def test_transitive_chain() -> None:
    """T is computed over the Interior, so S from T and R from S are too."""
    assert regions(lambda d, x: [
        [("T", reads_grid_var(d["u"], x))],
        [("S", d["T"] * d["T"] + 2)],
        [("R", d["S"] * d["S"] + 3)],
        [("v", d["R"] * d["u"])],
    ]) == [INTERIOR, INTERIOR, INTERIOR, INTERIOR]


def test_two_producers() -> None:
    """S reads T, computed over the Interior, and P, computed Everywhere, so S is computed over the Interior."""
    assert regions(lambda d, x: [
        [("T", reads_grid_var(d["u"], x))],
        [("P", reads_coords_only(d["u"], x))],
        [("S", d["T"] * d["P"] + 2)],
        [("v", d["S"] * d["u"])],
    ]) == [INTERIOR, EVERYWHERE, INTERIOR, INTERIOR]


def test_grid_var_writer_wider_than_tile_temp() -> None:
    """A loop that writes grid variables Everywhere must not read a tile temp computed only over the Interior."""
    m = f90_module(three_loops(reads_grid_var))
    fn = m.functions["rhs"]
    last = fn.eqn_complex.eqn_lists[2]
    for lhs in last.write_decls:
        last.write_decls[lhs] = EVERYWHERE  # As if v were analytic
    try:
        VanillaF90Generator(m)  # Generates the code of each function
    except GeneratorException as e:
        assert "Loop region Everywhere exceeds region Interior of tile temp 'S' from loop 1" in str(e), str(e)
    else:
        raise AssertionError("Expected a GeneratorException")


def test_region_algebra() -> None:
    boundary = IntentRegion.Boundary
    assert covers(EVERYWHERE, INTERIOR) and covers(EVERYWHERE, boundary) and covers(INTERIOR, INTERIOR)
    assert not covers(INTERIOR, EVERYWHERE) and not covers(INTERIOR, boundary)
    assert common_region(EVERYWHERE, INTERIOR) is INTERIOR and common_region(boundary, EVERYWHERE) is boundary
    assert common_region(EVERYWHERE, EVERYWHERE) is EVERYWHERE
    assert common_region(INTERIOR, boundary) is None and common_region(None, EVERYWHERE) is None


if __name__ == "__main__":
    test_tile_temps_from_interior()
    test_tile_temps_from_everywhere()
    test_transitive_chain()
    test_two_producers()
    test_grid_var_writer_wider_than_tile_temp()
    test_region_algebra()
    print("test_loop_region: all tests passed")
