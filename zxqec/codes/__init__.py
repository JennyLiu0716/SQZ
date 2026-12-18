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

"""Codes and logical operations: questions 1 and 2 of the paper.

* :func:`code_of` -- the stabilizer code a Clifford isometry encodes into, read
  off its generalized parity form, with outcome-dependent signs and canonical
  logical operators (:class:`StabilizerCode`); :func:`code_layers` -- what it
  reads (:class:`CodeLayers`: the reduced diagram, its rows ``L`` and ``M``, named
  and drawn); :func:`stabilizes` -- a Pauli string checked on a diagram itself;
* :class:`PauliString` -- a Pauli operator with a possibly symbolic sign;
* :func:`iap_normal_form` -- a Clifford isometry (such as a code's ideal
  encoder) in isometry affine-with-phases normal form (:class:`IAPNormalForm`),
  computed from :func:`reduced_ap_form`, the reduced AP form of its Choi state
  (:class:`APForm`).
* :func:`projector_normal_form` -- a Clifford projector, such as a round of
  checks, in generalised Tanner graph normal form: one diagram for each projector
  (:class:`ProjectorNormalForm`).
* :func:`clifford_supports` -- the input and output supports of any Clifford
  map, not only an isometry (the paper's Proposition 3.1; :class:`CliffordSupports`).
* :func:`check_diagram` -- the checks of a CSS code as a ZX-diagram, to see its
  shape with :func:`~zxqec.spacetime.draw_relaxed`; :func:`surface_code_checks`.
"""

from .checks import check_diagram, surface_code_checks
from .code import (CodeLayers, NotACodeError, OutcomeDependentCodeError, StabilizerCode, code_layers, code_of,
                   stabilizes)
from .iapnf import APForm, IAPNormalForm, iap_normal_form, reduced_ap_form
from .logical import Branch, LogicalAction, glue, logical_action
from .pauli import PauliString, phase_sum
from .projector_nf import NotAProjectorError, ProjectorNormalForm, projector_normal_form
from . import flow
from .tableau import (CliffordPlusPhases, CliffordSupports, CliffordTableau, NotCliffordError, clifford_plus_phases,
                      clifford_supports, clifford_tableau)

__all__ = ['StabilizerCode', 'NotACodeError', 'OutcomeDependentCodeError', 'code_of', 'code_layers', 'CodeLayers',
           'stabilizes', 'PauliString', 'phase_sum',
           'logical_action', 'LogicalAction', 'Branch', 'glue', 'iap_normal_form', 'IAPNormalForm',
           'reduced_ap_form', 'APForm', 'projector_normal_form', 'ProjectorNormalForm', 'NotAProjectorError',
           'check_diagram', 'surface_code_checks',
           'clifford_tableau', 'CliffordTableau', 'clifford_plus_phases', 'CliffordPlusPhases', 'NotCliffordError',
           'clifford_supports', 'CliffordSupports']
