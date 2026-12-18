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

"""Protocol-level abstraction over PyZX circuits.

* :class:`QProgram` -- a protocol as a sequence of circuit stages and qubit
  permutations on a hardware layout, producing one master space-time
  ZX-diagram on demand and the sub-diagram of any stage or block;
* :class:`LevelManager` / :class:`Block` -- hierarchical *level-up* of
  consecutive stages into blocks (a syndrome-extraction round, a logical gate)
  and merging of blocks separated only by stages on other qubits; a level-up can
  also rewrite the block it makes (``rewrite='gpf'``, ``'full_reduce'``, ...;
  :meth:`QProgram.reduced_block`, :meth:`QProgram.reduced_level` for a whole level,
  :mod:`~zxqec.qprogram.rewrites`);
* :class:`ParityControlled` -- a correction applied when the XOR of some
  measurement outcomes is 1 (feed-forward), kept symbolic in the diagram;
* :func:`program_from_stim` -- a program from a circuit in Stim's text format;
* :meth:`QProgram.check_borders` -- do the blocks of a level fit together: at each
  border the arriving code against the code the next block keeps (the paper's
  Proposition 3.1; :meth:`QProgram.block_supports`, :mod:`~zxqec.qprogram.borders`);
* :func:`compare_programs` -- two programs compared block by block: the same
  codes, the same logical operations up to a Pauli frame, the same detectors;
* :func:`check_detectors` -- declared detectors (e.g. Stim's ``DETECTOR`` lines)
  checked against the ones the tool derives: deterministic with their value,
  not deterministic with two runs as evidence, or unknown;
* :func:`circuit_distance` -- the circuit distance of Clifford stages, with Stim
  and ``codedistance`` (optional dependencies); :func:`z_distance_through_t` --
  the Z distance of stages with ``T`` gates, after checking that removing them is exact;
* :func:`check_distance` -- L. Yeh's distance-checking pipeline: stages cut by gate
  type (:func:`split_by_gate_type`), circuit distances of the Clifford runs, and the
  non-Clifford stages grouped and checked term by term (:func:`~zxqec.gpf.decompose_terms`);
* :func:`find_corrections` -- the Pauli corrections, at the end of a program, that make
  every run do what the run with every outcome 0 does, read off the Z-X and X-Z
  normal forms (L. Yeh's "universal gadget fixing");
* :func:`pauli_errors` -- every pattern of Pauli errors at chosen places, sorted into
  caught by the checks, harmless and wrong: the leading term of the output error
  of a protocol that keeps only runs whose checks pass (e.g. magic-state distillation);
* :func:`error_formulas` -- a Pauli error after every gate as Boolean switches, pushed
  to the results and outputs and reduced once: which detectors each error flips,
  every single error sorted the same way, the fewest wrong faults (the fault distance)
  and sampling with a probability per gate, with ``T`` gates included;
* :func:`program_noise` -- circuit-level noise (gates, waiting qubits, preparations, resets and
  measurements) placed on any program that :func:`error_formulas` reads, as faults of it;
  :func:`circuit_noise` reads the noise lines of a Stim file instead, and :func:`uniform_noise`
  adds such lines to a circuit without noise;
* :func:`search_lowest_wrong` -- the fewest faults that are wrong, proposed by a solver
  (OR-Tools, optional) and decided by :meth:`ErrorFormulas.classify`, for programs where
  trying every pattern is too slow; :func:`branch_model` is what the solver is told.
"""

from .borders import BlockSupports, Border, BorderReport
from .circuit_noise import CircuitNoise, NoiseLocation, circuit_noise, program_noise, uniform_noise
from .compare import BlockComparison, ProgramComparison, compare_programs
from .declared import DeclaredDetector, DetectorCheck, check_detectors
from .distance import (CircuitDistance, Fault, NotCliffordError, NotPhaseFreeError, TRemovalError, circuit_distance,
                       without_gates, z_distance_through_t)
from .distance_check import DistanceCheck, GroupCheck, SplitProgram, check_distance, split_by_gate_type
from .corrections import Corrections, find_corrections
from .errors import PauliErrors, pauli_errors
from .faults import ErrorFormulas, Place, TFlip, error_formulas
from .fault_search import BranchModel, Candidate, SearchResult, SolveRecord, branch_model, search_lowest_wrong
from .feedforward import ParityControlled
from .levels import Block, LevelManager
from .program import QProgram, Stage, same_layer
from .rewrites import REWRITES, ReducedBlock, ReducedLevel, register_rewrite
from .stim_text import StimCircuit, parse_stim, program_from_stim

__all__ = ['QProgram', 'Stage', 'same_layer', 'Block', 'LevelManager', 'ParityControlled',
           'BlockSupports', 'Border', 'BorderReport',
           'StimCircuit', 'parse_stim', 'program_from_stim',
           'BlockComparison', 'ProgramComparison', 'compare_programs',
           'DeclaredDetector', 'DetectorCheck', 'check_detectors',
           'CircuitDistance', 'Fault', 'NotCliffordError', 'NotPhaseFreeError', 'TRemovalError', 'circuit_distance',
           'without_gates', 'z_distance_through_t', 'REWRITES', 'ReducedBlock', 'ReducedLevel', 'register_rewrite',
           'check_distance', 'split_by_gate_type', 'SplitProgram', 'GroupCheck', 'DistanceCheck',
           'PauliErrors', 'pauli_errors', 'Corrections', 'find_corrections',
           'ErrorFormulas', 'Place', 'TFlip', 'error_formulas',
           'CircuitNoise', 'NoiseLocation', 'circuit_noise', 'program_noise', 'uniform_noise',
           'BranchModel', 'Candidate', 'SearchResult', 'SolveRecord', 'branch_model', 'search_lowest_wrong']
