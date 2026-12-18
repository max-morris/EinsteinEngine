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
from typing import Callable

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

INTERIOR, EVERYWHERE = IntentRegion.Interior, IntentRegion.Everywhere


def reads_grid_var(u: Expr, x: Symbol) -> Expr:
    rhs: Expr = u * u + 1  # Reads u over the Interior, so the loop runs over the Interior
    return rhs


def reads_coords_only(u: Expr, x: Symbol) -> Expr:
    rhs: Expr = x * x + 1  # Reads no grid variables, so the loop runs Everywhere
    return rhs


def f90_module(producer: Producer) -> VanillaF90Module:
    """Loop 0 writes the tile temp T, loop 1 computes the tile temp S from T alone, and loop 2 writes the grid variable v."""
    m = VanillaF90Module("loop_regions")
    fn = m.create_function("rhs")
    u, v, T, S = (m.decl(n, []) for n in ["u", "v", "T", "S"])
    x, _, _ = m.mk_coords()
    fn.add_eqn(T, producer(u, x))
    fn.split_loop()
    fn.add_eqn(S, T * T + 2)
    fn.split_loop()
    fn.add_eqn(v, S * u)
    m.bake()
    return m


def f90_regions(producer: Producer) -> list[IntentRegion]:
    """The region of each loop of the code generated from `f90_module`."""
    code = F90Visitor().visit(VanillaF90Generator(f90_module(producer)).generate_submodule_code("rhs"))
    return [{"(ngz + 1), (nz - ngz)": INTERIOR, "1, nz": EVERYWHERE}[b] for b in re.findall(r"DO k = (.*?)\s*$", code, re.M)]


def cpp_regions(producer: Producer) -> list[IntentRegion]:
    """The same function as in `f90_module`, generated for CarpetX."""
    gf = ThornDef("TestLoopRegion", "LoopRegion")
    u, v, T, S = (gf.decl(n, [], centering=Centering.VVV) for n in ["u", "v", "T", "S"])
    x, _, _ = gf.mk_coords()
    fn = gf.create_function("rhs", ScheduleBin.Evolve)
    fn.add_eqn(T, producer(u, x))
    fn.split_loop()
    fn.add_eqn(S, T * T + 2)
    fn.split_loop()
    fn.add_eqn(v, S * u)
    gf.bake()

    gen = CppCarpetXGenerator(gf)
    code = CppVisitor(gen).visit(gen.generate_function_code("rhs"))
    return [{"int": INTERIOR, "all": EVERYWHERE}[r] for r in re.findall(r"\bloop_(int|all)_device\b", code)]


def test_tile_temps_from_interior() -> None:
    """Loop 1 reads only tile temps written over the Interior, so it runs over the Interior, not Everywhere."""
    assert f90_regions(reads_grid_var) == [INTERIOR, INTERIOR, INTERIOR]
    assert cpp_regions(reads_grid_var) == [INTERIOR, INTERIOR, INTERIOR]


def test_tile_temps_from_everywhere() -> None:
    """Loop 1 reads only tile temps written Everywhere, so it still runs Everywhere."""
    assert f90_regions(reads_coords_only) == [EVERYWHERE, EVERYWHERE, INTERIOR]
    assert cpp_regions(reads_coords_only) == [EVERYWHERE, EVERYWHERE, INTERIOR]


def test_grid_var_writer_wider_than_tile_temp() -> None:
    """A loop that writes grid variables Everywhere must not read a tile temp computed only over the Interior."""
    m = f90_module(reads_grid_var)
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
    test_grid_var_writer_wider_than_tile_temp()
    test_region_algebra()
    print("test_loop_region: all tests passed")
