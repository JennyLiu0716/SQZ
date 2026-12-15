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

"""Do the blocks of a level fit together? The code check at the borders (the paper's Proposition 3.1).

Each block is a map from the qubits entering it to the qubits leaving it.
Proposition 3.1 gives its *input support*, the states it keeps, and its *output
support*, what it can give out, both as stabilizer codes
(:func:`~zxqec.codes.clifford_supports`; :meth:`QProgram.block_supports`).

At the border between two blocks, the code the qubits *arrive* in is the output
support of the program up to the border: Proposition 3.1 on that prefix. This
carries a code through every block before, a unitary one included (Corollary E.1
of the paper). It is compared with the input support of the next block, the code
that block *keeps*:

* ``same``: the next block keeps exactly the arriving code;
* ``inside``: every check the next block keeps is already a check of the
  arriving code (it measures checks of the code, or keeps every state);
* ``compatible``: every check commutes with the arriving code, but the next
  block keeps checks the code does not have (it projects further);
* ``noncommuting``: a check the next block keeps does not commute with the
  arriving code: the code changes here, on purpose (a logical readout, a change
  of code) or not (a wiring error);
* ``never``: a check is in both with opposite signs in every run, so the two never
  fit: the program is zero;
* ``unknown``: a support could not be read (:attr:`Border.note` says why).

The first three are *soft* borders (drawn with a gradient), the next two *hard*.
A check in both whose signs depend on outcomes gives a parity of outcomes that
must be 0 for the run to go on (:attr:`Border.conditions`): a detector at the
border. Each border also compares the left block alone with the next one
(:attr:`Border.alone`), the check without the code carried from before.

A block or prefix with non-Clifford phases is read through its Clifford part
(:meth:`~zxqec.codes.CliffordPlusPhases.surviving_stabilizers`, the paper's
Corollary E.3, and :meth:`~zxqec.codes.CliffordPlusPhases.surviving_input_stabilizers`):
checks that surely hold, though there may be more (``exact`` is ``False``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..codes import PauliString

__all__ = ['BlockSupports', 'Border', 'BorderReport', 'block_supports', 'check_borders']

SOFT = ('same', 'inside', 'compatible')
HARD = ('noncommuting', 'never')


@dataclass
class BlockSupports:
    """The input and output supports of a diagram cut out of a program, on the program's qubits."""
    label: str
    inputs: tuple[int, ...]                          #: program qubit of each input wire, in order
    outputs: tuple[int, ...]                         #: program qubit of each output wire, in order
    input_stabilizers: list[PauliString] | None      #: on ``inputs``; ``None`` if not read
    output_stabilizers: list[PauliString] | None     #: on ``outputs``; ``None`` if not read
    exact: bool = True       #: ``False``: read through the Clifford part, so there may be more checks
    zero: bool = False       #: the map is zero in every run
    detectors: list[Any] = field(default_factory=list)   #: parities of outcomes that must be 0
    note: str = ''

    @property
    def unitary(self) -> bool:
        """A Clifford map that keeps every state and can give out every state: a unitary."""
        return (self.exact and not self.zero and len(self.inputs) == len(self.outputs)
                and self.input_stabilizers == [] and self.output_stabilizers == [])

    def describe(self) -> str:
        head = "{}: {} -> {} qubits".format(self.label, len(self.inputs), len(self.outputs))
        if self.zero:
            return head + ", the zero map"
        if self.input_stabilizers is None:
            return head + ", not read: " + self.note
        lines = [head + ("" if self.exact else " (non-Clifford: checks of its Clifford part, maybe not all)")]
        lines.append("  keeps (input support):     " + _show(self.input_stabilizers, self.inputs))
        lines.append("  gives out (output support): " + _show(self.output_stabilizers, self.outputs))
        if self.detectors:
            lines.append("  zero unless: " + ', '.join('{} = 0'.format(d) for d in self.detectors))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.describe()


@dataclass
class Border:
    """The border between block ``left`` and block ``right`` (= ``left + 1``) of a level."""
    left: int
    right: int
    left_label: str
    right_label: str
    arriving: BlockSupports | None       #: the program up to the border; its output support is the arriving code
    keeps: BlockSupports | None          #: the next block; its input support is the code it keeps
    verdict: str                         #: 'same', 'inside', 'compatible', 'noncommuting', 'never' or 'unknown'
    conditions: list[Any] = field(default_factory=list)   #: parities that must be 0 for the run to go on
    clashes: list[tuple[PauliString, PauliString]] = field(default_factory=list)  #: pairs that do not commute
    alone: str = 'unknown'               #: the verdict for the left block alone (its own output support)
    note: str = ''

    @property
    def soft(self) -> bool:
        """The codes fit (``same``, ``inside`` or ``compatible``): drawn with a gradient."""
        return self.verdict in SOFT

    @property
    def exact(self) -> bool:
        """Both codes were read exactly. With non-Clifford phases on a side they are containing codes:
        ``noncommuting`` and ``never`` still hold, but a soft verdict only means that no clash was found."""
        return bool(self.arriving is not None and self.arriving.exact and self.keeps is not None and self.keeps.exact)

    @property
    def hard(self) -> bool:
        """The code changes or the blocks never fit (``noncommuting`` or ``never``): drawn as a hard edge."""
        return self.verdict in HARD

    def describe(self) -> str:
        lines = ["border {} | {}  ({} | {}): {}".format(self.left, self.right, self.left_label, self.right_label,
                                                         _WORDS.get(self.verdict, self.verdict))]
        if self.arriving is not None and self.arriving.output_stabilizers is not None:
            lines.append("  arriving code:        " + _show(self.arriving.output_stabilizers, self.arriving.outputs))
        if self.keeps is not None and self.keeps.input_stabilizers is not None:
            lines.append("  the next block keeps: " + _show(self.keeps.input_stabilizers, self.keeps.inputs))
        for a, b in self.clashes[:3]:
            lines.append("  does not commute: {} and {}".format(a, b))
        if len(self.clashes) > 3:
            lines.append("  ... {} pairs in all".format(len(self.clashes)))
        if self.conditions:
            lines.append("  must hold: " + ', '.join('{} = 0'.format(c) for c in self.conditions))
        lines.append("  left block alone: " + _WORDS.get(self.alone, self.alone))
        if not self.exact and self.soft:
            lines.append("  (non-Clifford gates on a side: no clash among the checks that surely hold; "
                         "there may be more)")
        if self.note:
            lines.append("  note: " + self.note)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.describe()


@dataclass
class BorderReport:
    """The borders of one level, in order (:func:`check_borders`)."""
    level: int
    blocks: list[BlockSupports]
    borders: list[Border]

    @property
    def ok(self) -> bool:
        """Every border is soft."""
        return all(b.soft for b in self.borders)

    def table(self) -> str:
        rows = [("border", "arriving", "next keeps", "verdict", "detectors", "left alone")]
        for b in self.borders:
            rows.append(("{} {} | {} {}".format(b.left, b.left_label, b.right, b.right_label),
                         _count(b.arriving.output_stabilizers if b.arriving else None),
                         _count(b.keeps.input_stabilizers if b.keeps else None),
                         b.verdict + ("" if b.exact or not b.soft else " *"),
                         str(len(b.conditions)) if b.conditions else "", b.alone))
        widths = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
        lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
        if any(not b.exact and b.soft for b in self.borders):
            lines.append("* non-Clifford gates on a side: no clash among the checks that surely hold; "
                         "there may be more")
        lines.append("detectors: parities of outcomes that must be 0 at the border (describe() lists them)")
        return "\n".join(lines)

    def describe(self) -> str:
        return "\n".join(b.describe() for b in self.borders)

    def __str__(self) -> str:
        return self.table()


_WORDS = {'same': 'same code',
          'inside': 'fits: the next block keeps only checks of the arriving code',
          'compatible': 'fits: everything commutes, and the next block adds checks',
          'noncommuting': 'the code changes: a check the next block keeps does not commute with the arriving code',
          'never': 'never fits: a check has opposite signs on the two sides',
          'unknown': 'not known'}


# -- reading the supports ----------------------------------------------------------------------------------

def _labels(g: Any, boundary: Any) -> tuple[int, ...]:
    from ..spacetime.subdiagram import get_logical_qubit
    return tuple(get_logical_qubit(g, b) for b in boundary)


def read_supports(g: Any, label: str = '') -> BlockSupports:
    """The supports of the diagram ``g`` cut out of a program (inputs and outputs labelled by program qubit)."""
    from ..codes import NotACodeError, NotCliffordError, OutcomeDependentCodeError, clifford_plus_phases
    from ..codes import clifford_supports
    ins, outs = _labels(g, g.inputs()), _labels(g, g.outputs())
    try:
        sup = clifford_supports(g)
        return BlockSupports(label, ins, outs, list(sup.input_stabilizers), list(sup.output_stabilizers),
                             zero=sup.zero, detectors=list(sup.detectors))
    except NotCliffordError:
        pass
    except (OutcomeDependentCodeError, NotImplementedError, ValueError) as e:
        return BlockSupports(label, ins, outs, None, None, note=str(e))
    try:
        cp = clifford_plus_phases(g)
        return BlockSupports(label, ins, outs, cp.surviving_input_stabilizers(), cp.surviving_stabilizers(),
                             exact=False)
    except NotACodeError:
        return BlockSupports(label, ins, outs, [], [], exact=False, zero=True)
    except (OutcomeDependentCodeError, NotImplementedError, ValueError) as e:
        return BlockSupports(label, ins, outs, None, None, exact=False, note=str(e))


def _label(program: Any, level: int, index: int) -> str:
    b = program.block(level, index)
    return b.name if b.name is not None else str(index)


def block_supports(program: Any, level: int, index: int) -> BlockSupports:
    """The input and output supports of block ``index`` of ``level`` (Proposition 3.1), on the program's qubits."""
    return read_supports(program.block_graph(level, index, classical=False), _label(program, level, index))


def check_borders(program: Any, level: int) -> BorderReport:
    """Compare, at every border of ``level``, the arriving code with the code the next block keeps."""
    n = program.levels.level_size(level)
    blocks = [block_supports(program, level, i) for i in range(n)]
    borders = []
    for i in range(n - 1):
        left, right = program.block(level, i), program.block(level, i + 1)
        lab_l, lab_r = blocks[i].label, blocks[i + 1].label
        if right.first != left.last + 1:
            borders.append(Border(i, i + 1, lab_l, lab_r, None, blocks[i + 1], 'unknown',
                                  note="the blocks are not next to each other in time"))
            continue
        arriving = read_supports(program.prefix_graph(left.last), 'stages 0..{}'.format(left.last))
        verdict, conditions, clashes, note = _compare(arriving, blocks[i + 1])
        alone = _compare(blocks[i], blocks[i + 1])[0]
        borders.append(Border(i, i + 1, lab_l, lab_r, arriving, blocks[i + 1], verdict, conditions, clashes,
                              alone, note))
    return BorderReport(level, blocks, borders)


# -- comparing two codes -----------------------------------------------------------------------------------

def _compare(left: BlockSupports, right: BlockSupports) -> tuple[str, list[Any], list[Any], str]:
    """The verdict for ``left``'s output support against ``right``'s input support, the conditions, the clashes."""
    from ..codes.gf2 import nullspace, rank
    from ..codes.iapnf import _Pauli, _product
    from ..codes.pauli import phase_sum
    if left.zero or right.zero:
        return 'never', [], [], "a side is the zero map"
    a, b = left.output_stabilizers, right.input_stabilizers
    if a is None or b is None:
        return 'unknown', [], [], left.note or right.note
    labels = list(left.outputs) + [q for q in right.inputs if q not in left.outputs]
    note = ''
    if set(left.outputs) != set(right.inputs):
        note = "qubits on one side only: {}".format(sorted(set(left.outputs) ^ set(right.inputs)))
    pa = [_extend(p, left.outputs, labels) for p in a]
    pb = [_extend(p, right.inputs, labels) for p in b]
    clashes = [(a[i], b[j]) for i, p in enumerate(pa) for j, q in enumerate(pb) if not p.commutes_with(q)]
    n = len(labels)
    # the checks in both (up to sign): a combination of a's rows equal to a combination of b's rows
    conditions: list[Any] = []
    never = False
    if pa and pb:
        rows = np.array([p.symplectic for p in pa + pb], np.uint8).reshape(len(pa) + len(pb), 2 * n)
        for c in nullspace(rows.T.copy()):
            sa = _product([_Pauli.of(p) for p in pa], c[:len(pa)], n).sign()
            sb = _product([_Pauli.of(q) for q in pb], c[len(pa):], n).sign()
            s = phase_sum([sa, sb])
            if isinstance(s, int):
                never = never or s == 1
            else:
                conditions.append(s)
    ra = rank(np.array([p.symplectic for p in pa], np.uint8).reshape(len(pa), 2 * n)) if pa else 0
    rb = rank(np.array([p.symplectic for p in pb], np.uint8).reshape(len(pb), 2 * n)) if pb else 0
    rab = rank(np.array([p.symplectic for p in pa + pb], np.uint8).reshape(len(pa) + len(pb), 2 * n)) \
        if pa or pb else 0
    if never:
        verdict = 'never'
    elif clashes:
        verdict = 'noncommuting'
    elif rab == ra == rb:
        verdict = 'same'
    elif rab == ra:
        verdict = 'inside'
    else:
        verdict = 'compatible'
    return verdict, conditions, clashes, note


def _extend(p: PauliString, own: tuple[int, ...], labels: list[int]) -> PauliString:
    """``p`` on the qubits ``own`` as a string on ``labels`` (identity on the others)."""
    where = {q: j for j, q in enumerate(own)}
    x = tuple(p.x[where[q]] if q in where else 0 for q in labels)
    z = tuple(p.z[where[q]] if q in where else 0 for q in labels)
    return PauliString(x, z, p.sign)


def _show(paulis: list[PauliString] | None, qubits: tuple[int, ...]) -> str:
    if paulis is None:
        return "not read"
    if not paulis:
        return "none (every state)"
    return "{} on qubits {}".format(', '.join(str(p) for p in paulis), list(qubits))


def _count(paulis: list[PauliString] | None) -> str:
    if paulis is None:
        return "?"
    return "every state" if not paulis else "{} check{}".format(len(paulis), '' if len(paulis) == 1 else 's')
