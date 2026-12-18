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

"""The normal form of a Clifford projector: the generalised Tanner graph normal form.

Yeh, Huang, Kissinger, Li and van de Wetering (*A three-way normal form for
stabiliser codes*, Section 6, Proposition 6.3, in preparation) write the
projector onto the code space of any stabilizer code as a CSS projector between
a diagonal Clifford and its adjoint. In diagram order:

``D^dag ; X checks ; Z checks ; D``

* ``D`` consists of ``S`` and ``CZ`` gates, given by a symmetric matrix ``G``:
  an ``S`` where ``G`` has a 1 on the diagonal, a ``CZ`` where it has a 1 off it;
* the checks are those of a CSS code ``(H_X, H_Z)``, each one spider, with its
  sign as its phase: the measurement of all ``X`` checks, then of all ``Z`` checks.

The stabilizer tableau of the code is then ``(H_X | H_X G)`` and ``(0 | H_Z)``
(their Theorem 6.1). For a CSS code ``D`` is empty.

:func:`projector_normal_form` computes it.

1. The stabilizers of the code are the output support of the map
   (:func:`~zxqec.codes.clifford_supports`), in reduced row echelon form. The
   rows without an ``X`` part are ``H_Z``; the others are ``(H_X | N)``.
2. ``G = R N + N^T R^T - R H_X N^T R^T`` with a right inverse ``R`` of ``H_X``
   (their Proposition 6.2).
3. The sign of each ``X`` check: its stabilizer compared with ``D X^h D^dag``.

**One form for each projector.** The source leaves choices open: the generators,
and the right inverse ``R`` (the check ``XZI`` has two different ``G``). Here they
are fixed: the reduced row echelon form, which is unique for a group, and the
``R`` on its pivots. Every step after that is deterministic, so two diagrams of
the same projector get the same form, and the form gives the projector back.
``D`` is fixed by these choices; it is not the one with the fewest gates.
Signs may be Boolean polynomials in measurement outcomes. They are written modulo
the detectors, in the earliest outcomes possible (:func:`~zxqec.gpf.reduce_modulo`).

**Not every map is a projector.** A gate, or a round of checks followed by a
correction, also has an input and an output code. The map is compared with its
normal form: the signed stabilizers of the two Choi states, which fix a Clifford
map up to a scalar, must agree (signs modulo the detectors). If they do not,
:class:`NotAProjectorError` is raised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
from pyzx.graph import Graph
from pyzx.graph.base import BaseGraph
from pyzx.utils import EdgeType, VertexType

from .flow import _echelon
from .gf2 import as_matrix
from .iapnf import _Pauli
from .pauli import PauliString
from .pauli import phase_sum as _sum

__all__ = ['NotAProjectorError', 'ProjectorNormalForm', 'projector_normal_form']


class NotAProjectorError(ValueError):
    """The map is not a projector, up to a non-zero scalar."""


@dataclass
class ProjectorNormalForm:
    """A Clifford projector ``D^dag ; X checks ; Z checks ; D``; see the module docstring.

    Qubits are numbered from 0, the same on the input and the output side;
    ``qubits`` labels them. A sign may be a Boolean polynomial in outcomes.
    """
    n: int
    qubits: tuple[Any, ...]
    x_rows: np.ndarray                         #: ``H_X``: the X checks, in reduced row echelon form
    x_signs: tuple[Any, ...]                   #: their signs
    z_rows: np.ndarray                         #: ``H_Z``: the Z checks, in reduced row echelon form
    z_signs: tuple[Any, ...]                   #: their signs
    g: np.ndarray                              #: ``G``, symmetric: the gates of ``D``
    detectors: list[Any] = field(default_factory=list)   #: the map is zero unless each of these parities is 0

    @property
    def s_gates(self) -> tuple[int, ...]:
        """The qubits with an ``S`` gate in ``D``."""
        return tuple(int(q) for q in np.flatnonzero(np.diagonal(self.g)))

    @property
    def cz_gates(self) -> tuple[tuple[int, int], ...]:
        """The pairs of qubits with a ``CZ`` gate in ``D``."""
        return tuple((int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(self.g, 1))))

    @property
    def is_css(self) -> bool:
        """``D`` is empty: the projector onto a CSS code."""
        return not self.g.any()

    def __eq__(self, other: object) -> bool:
        """The same projector: the same checks, signs and ``D`` (``qubits`` and ``detectors`` are not compared)."""
        if not isinstance(other, ProjectorNormalForm):
            return NotImplemented
        same = lambda a, b: a.shape == b.shape and bool((a == b).all())
        return (self.n == other.n and same(self.x_rows, other.x_rows) and same(self.z_rows, other.z_rows)
                and same(self.g, other.g)
                and all(str(_sum([a, b])) == '0' for a, b in zip(self.x_signs + self.z_signs,
                                                                 other.x_signs + other.z_signs)))

    def stabilizers(self) -> list[PauliString]:
        """The signed stabilizers of the code it projects onto: ``(H_X | H_X G)``, then ``(0 | H_Z)``."""
        out = []
        for h, s in zip(self.x_rows, self.x_signs):
            p = _through_d(h, self.g)
            out.append(PauliString.from_arrays(p.x, p.z, _sum([p.sign(), s])))
        return out + [PauliString.from_arrays(np.zeros(self.n, np.uint8), h, s)
                      for h, s in zip(self.z_rows, self.z_signs)]

    # -- reading it ---------------------------------------------------------------------------------

    def describe(self) -> str:
        """The layers in words."""
        lab = lambda q: str(self.qubits[q])
        sgn = lambda s: '' if str(s) == '0' else ' (phase {} pi)'.format('({})'.format(s) if '+' in str(s) else s)
        checks = lambda rows, signs: ', '.join('{' + ', '.join(lab(q) for q in np.flatnonzero(r)) + '}' + sgn(s)
                                               for r, s in zip(rows, signs)) or 'none'
        lines = ['projector normal form on {} qubit(s): D^dag ; X checks ; Z checks ; D'.format(self.n),
                 '  X checks  ' + checks(self.x_rows, self.x_signs),
                 '  Z checks  ' + checks(self.z_rows, self.z_signs),
                 '  D         ' + ('none (CSS)' if self.is_css else 'S on {}; CZ {}'.format(
                     ', '.join(lab(q) for q in self.s_gates) or 'none',
                     ', '.join('{}-{}'.format(lab(a), lab(b)) for a, b in self.cz_gates) or 'none'))]
        if self.detectors:
            lines.append('  zero unless: ' + ', '.join('{} = 0'.format(d) for d in self.detectors))
        return '\n'.join(lines)

    def __str__(self) -> str:
        return self.describe()

    # -- the diagram --------------------------------------------------------------------------------

    def to_graph(self) -> BaseGraph:
        """The ZX-diagram of the layers, laid out from the inputs (left) to the outputs (right).

        Columns: ``D^dag`` (row 1), the spiders of the X checks (row 2.5) and the
        qubits they touch (row 4), the qubits the Z checks touch (row 5) and their
        spiders (row 6.5), ``D`` (row 8), the outputs (row 9). A qubit that a layer
        does not touch has no spider there. Up to a non-zero scalar.
        """
        g, n = Graph(), self.n
        for s in self.x_signs + self.z_signs:
            for v in getattr(s, 'free_vars', lambda: set())():
                g.var_registry.set_type(v.name, True)
        ins = [g.add_vertex(VertexType.BOUNDARY, q, 0) for q in range(n)]
        last = list(ins)

        def on_wire(kind: VertexType, q: int, row: float, phase: Any = 0) -> Any:
            v = g.add_vertex(kind, q, row, phase)
            g.add_edge((last[q], v))
            last[q] = v
            return v

        def diagonal(row: float, angle: Fraction) -> None:
            at = {q: on_wire(VertexType.Z, q, row, angle if self.g[q, q] else 0) for q in range(n) if self.g[q].any()}
            for a, b in self.cz_gates:
                g.add_edge((at[a], at[b]), EdgeType.HADAMARD)

        def checks(rows: np.ndarray, signs: Sequence[Any], check: VertexType, wire: VertexType,
                   row: float, check_row: float) -> None:
            at = {q: on_wire(wire, q, row) for q in range(n) if rows[:, q].any()}
            m = len(rows)
            for i, (h, s) in enumerate(zip(rows, signs)):      # always between two wires, never on one
                y = (2 * i + 1) * (n - 1) // (2 * m) + 0.5 if m < n else i - 0.5
                v = g.add_vertex(check, y, check_row, s)
                for q in np.flatnonzero(h):
                    g.add_edge((v, at[int(q)]))

        diagonal(1, Fraction(3, 2))
        checks(self.x_rows, self.x_signs, VertexType.Z, VertexType.X, 4, 2.5)
        checks(self.z_rows, self.z_signs, VertexType.X, VertexType.Z, 5, 6.5)
        diagonal(8, Fraction(1, 2))
        outs = [g.add_vertex(VertexType.BOUNDARY, q, 9) for q in range(n)]
        for q in range(n):
            g.add_edge((last[q], outs[q]))
        g.set_inputs(tuple(ins))
        g.set_outputs(tuple(outs))
        g.rebind_variables_to_registry()
        return g

    def draw(self, figsize: tuple[float, float] | None = None, labels: bool = False, **kwargs: Any) -> Any:
        """PyZX's drawing of :meth:`to_graph`, with the layers shaded and named.

        Each sign is written beside its check, between two wires: to the left of an X
        check, to the right of a Z check, two results on a line. A long sign moves
        ``D^dag`` or ``D`` one row away, so that it does not run into their gates.
        """
        from pyzx.drawing import draw_matplotlib
        from pyzx.utils import get_mode, settings

        from ..spacetime.drawing import _finish

        figsize = figsize or (7, 0.55 * max(self.n, 1) + 1.2)
        g = self.to_graph()
        left, right = (int(not self.is_css and any('+' in str(s) for s in signs))
                       for signs in (self.x_signs, self.z_signs))
        for v in g.vertices():
            g.set_row(v, g.row(v) - left if g.row(v) <= 1 else g.row(v) + right if g.row(v) >= 8 else g.row(v))
        mode = get_mode()
        settings.mode = "notebook"
        try:
            fig = draw_matplotlib(g, figsize=figsize, labels=labels, **kwargs)
        finally:
            settings.mode = mode
        ax = fig.axes[0]
        for t in ax.texts:                                     # PyZX writes a phase, in blue, 0.5 below its spider
            (x, y), side = t.get_position(), {2.5: -1, 6.5: 1}.get(t.get_position()[0])
            if side and t.get_color() == 'blue':
                terms = t.get_text().split(' + ')
                t.set_text(' +\n'.join(' + '.join(terms[i:i + 2]) for i in range(0, len(terms), 2)))
                t.set(position=(x + 0.28 * side, y + 0.5), ha='right' if side < 0 else 'left', va='center')
                t.set_bbox(dict(facecolor='white', edgecolor='none', alpha=0.8, pad=0.3))
        top = ax.get_ylim()[1]
        layers = [((0.6 - left, 1.4 - left), r'$D^\dagger$', '#8c8cd9', not self.is_css),
                  ((2.1, 4.4), 'X checks', '#8fbf8f', len(self.x_rows)),
                  ((4.6, 6.9), 'Z checks', '#d98c8c', len(self.z_rows)),
                  ((7.6 + right, 8.4 + right), '$D$', '#8c8cd9', not self.is_css)]
        for (lo, hi), name, color, there in layers:
            if there:
                ax.axvspan(lo, hi, color=color, alpha=0.12, zorder=-1)
                ax.text((lo + hi) / 2, top, name, ha='center', va='bottom', fontsize=9, color=color)
        return _finish(fig)


# -- computing it ---------------------------------------------------------------------------------

def projector_normal_form(e: Any) -> ProjectorNormalForm:
    """The normal form of a Clifford projector (see the module docstring), up to a non-zero scalar.

    ``e`` is a ZX-diagram of a Clifford map whose ``i``-th input and ``i``-th
    output are the same qubit (a block that measures checks, or the logical
    action ``L`` of a block, :attr:`LogicalAction.graph`; Boolean phases allowed),
    or a :class:`~zxqec.codes.StabilizerCode` (the projector onto its code space).
    Gaussian elimination, after the reduction of the diagram.

    Raises :class:`NotAProjectorError` if the map is not a projector, and
    :class:`~zxqec.codes.NotCliffordError` for a phase that is not a multiple of
    ``pi/2``.
    """
    from .code import StabilizerCode
    from .tableau import clifford_supports
    if isinstance(e, StabilizerCode):
        return _from_stabilizers(e.stabilizers, e.n, tuple(e.qubits))
    if not isinstance(e, BaseGraph):
        raise TypeError("expected a StabilizerCode or a ZX-diagram, not {}".format(type(e).__name__))
    n = len(e.outputs())
    if len(e.inputs()) != n:
        raise NotAProjectorError("not a projector: {} input(s) and {} output(s)".format(len(e.inputs()), n))
    supports = clifford_supports(e)
    if supports.zero:
        raise NotAProjectorError("not a projector: the zero map")
    nf = _from_stabilizers(supports.output_stabilizers, n, tuple(range(n)), supports.detectors)
    if n:
        mine, its = _choi_rows(nf.to_graph()), _choi_rows(e)
        if [(p.x.tobytes(), p.z.tobytes()) for p in mine] != [(p.x.tobytes(), p.z.tobytes()) for p in its]:
            raise NotAProjectorError("not a projector: it does more than project onto the code it gives out")
        if any(str(_modulo(_sum([p.sign(), q.sign()]), nf.detectors)) != '0' for p, q in zip(mine, its)):
            raise NotAProjectorError("not a projector: the checks it keeps and those it gives out have different signs")
    return nf


def _from_stabilizers(paulis: Sequence[PauliString], n: int, qubits: tuple[Any, ...],
                      detectors: Sequence[Any] = ()) -> ProjectorNormalForm:
    """The normal form from independent commuting signed stabilizers, any generators of the group."""
    rows = _echelon([_Pauli.of(p) for p in paulis], n)         # columns x, then z: the pure Z rows come last, and the
    xs = [p for p in rows if p.x.any()]                        # z parts of the others are 0 on the pivots of those
    zs = [p for p in rows if not p.x.any()]
    h, nz = as_matrix([p.x for p in xs], n), as_matrix([p.z for p in xs], n)
    r = np.zeros((n, len(xs)), np.uint8)                       # the right inverse of H_X on its pivots
    for i, row in enumerate(h):
        r[np.flatnonzero(row)[0], i] = 1
    m = lambda *ms: np.linalg.multi_dot([a.astype(np.int64) for a in ms])
    g = ((m(r, nz) + m(nz.T, r.T) + m(r, h, nz.T, r.T)) % 2).astype(np.uint8)
    assert (g == g.T).all() and (m(h, g) % 2 == nz).all()
    return ProjectorNormalForm(
        n=n, qubits=qubits, x_rows=h, z_rows=as_matrix([p.z for p in zs], n), g=g, detectors=list(detectors),
        x_signs=tuple(_modulo(_sum([p.sign(), _through_d(p.x, g).sign()]), detectors) for p in xs),
        z_signs=tuple(_modulo(p.sign(), detectors) for p in zs))


def _through_d(h: np.ndarray, g: np.ndarray) -> _Pauli:
    """``D X^h D^dag``. On one qubit ``D X_j D^dag`` is ``X_j`` (``Y_j`` if there is an ``S`` on ``j``) times a ``Z``
    on every qubit joined to ``j`` by a ``CZ``: the string with x part ``j`` and z part row ``j`` of ``G``."""
    n = len(h)
    out = _Pauli(np.zeros(n, np.uint8), np.zeros(n, np.uint8))
    for j in np.flatnonzero(h):
        x = np.zeros(n, np.uint8)
        x[j] = 1
        out = out * _Pauli.hermitian(x, g[j])
    return out


def _modulo(sign: Any, detectors: Sequence[Any]) -> Any:
    """A sign written modulo the detectors, in the earliest outcomes possible, and in their order."""
    from ..gpf import reduce_modulo
    s = reduce_modulo(sign, detectors)
    return int(s) % 2 if isinstance(s, Fraction) else _sum([s])


def _choi_rows(g: BaseGraph) -> list[_Pauli]:
    """The signed stabilizers of the Choi state in reduced row echelon form: they fix a Clifford map up to a scalar."""
    from .tableau import _choi_generators
    return _echelon([_Pauli.of(p) for p in _choi_generators(g)], len(g.inputs()) + len(g.outputs()))
