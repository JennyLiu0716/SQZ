# zxqec - space-time ZX-diagrams for dynamic quantum error correction
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""2+1D space-time programs: two spatial dimensions plus time.

Builds on :mod:`pyzx.spacetime` (per-spider ``timestep`` / ``delay`` vertex
data, ASAP scheduling, ``time_slice``):

* :class:`Topology` -- hardware connectivity with 1D/2D/3D node coordinates;
* :mod:`~zxqec.spacetime.subdiagram` -- ``stage`` / ``logical_qubit`` vertex
  data and :func:`induced_subdiagram`, which cuts any set of spiders out of a
  program graph as a valid ZX-diagram;
* :mod:`~zxqec.spacetime.drawing` -- :func:`draw_program` (2D, time axis,
  block shading, borders between blocks), :func:`draw_block_boxes` (each block as a box
  with its normal form), :func:`draw_graph` (the same for any diagram), :func:`draw_slice` /
  :func:`draw_program_slices` (one time step of the 2+1D view, flat), :func:`draw_stage_layout` (one stage
  flat on the chip) and :func:`draw_program_3d` / :func:`draw_graph_3d` (2D space
  + 1D time) with matplotlib, for scripts and static figures; :func:`draw_level_3d`
  for the program as a level rewrites it;
* :mod:`~zxqec.spacetime.relax` -- :func:`relax_layout`, :func:`draw_relaxed` and
  :func:`draw_relaxed_3d`: a diagram laid out where a physical energy is lowest
  (Kamada-Kawai springs or a force simulation, with ``networkx``), no coordinates given;
  :func:`relaxed_topology` makes such a layout a :class:`Topology` for the qubits;
* :mod:`~zxqec.spacetime.web` -- the same views as interactive JavaScript
  widgets for notebooks (:func:`draw_web`, :func:`draw_program_web`),
  built on PyZX's d3 and three.js viewers;
* :mod:`~zxqec.spacetime.code_layout` -- :func:`code_layout` and :func:`draw_code_3d`:
  a reduced diagram in the variables of a code's faces (:func:`in_face_variables`),
  drawn in 3D on the code's layout like the textbook picture of the code (the
  Steane triangle at d = 3, with :func:`regular_triangle_coords`);
* a window for walking through the levels of a program, block by block, with
  each block's diagram before and after its rewrite (:func:`view_levels`), and
  the same with the program in 3D (:func:`view_levels_3d`).
"""

from .subdiagram import (
    LOGICAL_QUBIT_KEY, STAGE_KEY, get_logical_qubit, get_stage, induced_subdiagram,
    set_logical_qubit, set_stage, shift_timesteps,
)
from .drawing import (VIEWS, draw_checks, draw_graph, draw_graph_3d, draw_level_3d, draw_program, draw_program_3d,
                      draw_program_slices, draw_program_views, draw_slice, draw_slices, draw_stage_layout,
                      block_layout_3d, block_normal_form, block_spans, draw_block_3d, draw_block_boxes,
                      draw_blocks_3d, level_layout_3d, save_panels, slice_vertices)
from .topology import Topology
from .web import draw_program_web, draw_web
from .levels_view import LevelsView, LevelsView3D, view_levels, view_levels_3d
from .relax import RELAX_METHODS, SHADE_COLORS, draw_relaxed, draw_relaxed_3d, relax_layout, relaxed_topology
from .code_layout import (FACE_COLOURS, HEIGHTS, VIEW, VIEW_HUBS, CodeLayout, code_layout, draw_code_3d,
                          in_face_variables, regular_triangle_coords)

__all__ = [
    'Topology',
    'STAGE_KEY', 'LOGICAL_QUBIT_KEY',
    'get_stage', 'set_stage', 'get_logical_qubit', 'set_logical_qubit',
    'shift_timesteps', 'induced_subdiagram',
    'draw_program', 'draw_graph', 'draw_checks', 'draw_program_3d', 'draw_graph_3d', 'draw_program_views', 'VIEWS',
    'slice_vertices', 'draw_slice', 'draw_slices', 'draw_program_slices', 'draw_stage_layout',
    'draw_level_3d', 'level_layout_3d', 'draw_block_3d', 'block_layout_3d', 'draw_blocks_3d', 'block_spans', 'save_panels',
    'draw_block_boxes', 'block_normal_form',
    'draw_web', 'draw_program_web',
    'view_levels', 'LevelsView', 'view_levels_3d', 'LevelsView3D',
    'relax_layout', 'draw_relaxed', 'draw_relaxed_3d', 'relaxed_topology', 'RELAX_METHODS', 'SHADE_COLORS',
    'code_layout', 'draw_code_3d', 'CodeLayout', 'HEIGHTS', 'FACE_COLOURS', 'VIEW', 'VIEW_HUBS', 'in_face_variables',
    'regular_triangle_coords',
]
