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

"""``QProgram``: a quantum program as a sequence of stages on a hardware layout.

A program is built stage by stage. A stage is either a PyZX :class:`Circuit`
(a syndrome-extraction round, a logical gate, a single gate, ...) or a
permutation of the qubits over the hardware topology. The stages are
scheduled one after the other: within a stage the gates are placed as soon as
possible (:mod:`pyzx.spacetime`), and every stage starts on the tick after the
previous one finished. Consecutive gates of a stage on distinct qubits that carry
the same ``layer`` attribute (:func:`same_layer`; :func:`program_from_stim` sets it
on the gates of one ``T`` / ``T_DAG`` instruction) are placed as one: they start
when the last of their qubits is free, so a transversal layer sits on one time
step instead of being spread over the times its qubits become free. :meth:`QProgram.graph` returns the resulting master
space-time ZX-diagram, in which every spider carries ``timestep``, ``delay``,
``stage`` and ``logical_qubit`` vertex data and sits on the *physical* wire of
its qubit.

Stages can be grouped hierarchically into blocks ("level-up", see
:mod:`zxqec.qprogram.levels`), and the sub-diagram of any stage or block can
be extracted as a valid ZX-diagram for further reasoning with PyZX.

This is a rework of the thesis ``QProgram`` on top of unmodified PyZX: no
``GraphST`` subclass, no ``Permutation`` edge type; a permutation is a change
of the logical-to-physical mapping, drawn as identity spiders on the new wires.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyzx.circuit import Circuit
from pyzx.circuit.gates import HAD, ConditionalGate, Gate, Reset
from pyzx.circuit.graphparser import circuit_to_graph
from pyzx.graph import Graph
from pyzx.graph.base import BaseGraph
from pyzx.spacetime import set_delay, set_timestep, spacetime_metrics, time_extent, used_qubits
from pyzx.spacetime.scheduling import gate_duration
from pyzx.symbolic import new_var
from pyzx.utils import EdgeType, VertexType

from ..spacetime.subdiagram import (
    get_logical_qubit, get_stage, induced_subdiagram,
    set_logical_qubit, set_stage, shift_timesteps,
)
from ..spacetime.topology import Topology
from .feedforward import _ConditionalRotation, _gadget_form
from .levels import Block, LevelManager
from .rewrites import ReducedBlock, ReducedLevel, check_rewrite, reduce_block, reduce_level

__all__ = ['Stage', 'QProgram', 'same_layer']


def same_layer(gates: Sequence[Gate], layer: Any) -> list[Gate]:
    """Mark ``gates`` (on distinct qubits) as one layer, to be placed on one time step; returns them.

    ``layer`` is any value that the gates of the next and previous layers do not
    share. Only the time steps of the diagram change: the stage keeps its gates,
    one by one, for everything else (fault locations, summaries).
    """
    gates = list(gates)
    for gate in gates:
        gate.layer = layer        # type: ignore[attr-defined]
    return gates


class _Layer(Gate):
    """Consecutive gates of one layer, given to PyZX's scheduler as a single gate (see :func:`same_layer`)."""

    def __init__(self, gates: Sequence[Gate], name: str) -> None:
        self.gates = list(gates)
        self.targets = sorted({q for gate in self.gates for q in used_qubits(gate)})
        self.name = name          # type: ignore[misc]   # the key of its duration

    def __str__(self) -> str:
        return 'Layer({})'.format(', '.join(str(gate) for gate in self.gates))

    def to_graph(self, g: Any, q_mapper: Any, c_mapper: Any) -> None:
        for gate in self.gates:
            gate.to_graph(g, q_mapper, c_mapper)


def _grouped(gates: Sequence[Gate], durations: dict[Any, int]) -> list[Gate]:
    """``gates`` with each run of consecutive gates of one layer on distinct qubits merged into a :class:`_Layer`.

    The layer's duration, the longest of its gates', is added to ``durations``
    under the layer's name.
    """
    out: list[Gate] = []
    i = 0
    while i < len(gates):
        tag = getattr(gates[i], 'layer', None)
        j = i + 1
        while tag is not None and j < len(gates) and getattr(gates[j], 'layer', None) == tag:
            j += 1
        qubits = [q for gate in gates[i:j] for q in used_qubits(gate)]
        if j - i > 1 and len(qubits) == len(set(qubits)):
            name = 'Layer#{}'.format(len(durations))
            durations[name] = max(gate_duration(gate, durations) for gate in gates[i:j])
            out.append(_Layer(gates[i:j], name))
        else:
            out.extend(gates[i:j])
        i = j
    return out

# Symbolic variables that PyZX generates per circuit_to_graph call (measurement
# outcomes ``m1, m2, ...`` and reset randomness ``_r0, ...``).  They restart at
# every call, so they are renamed per stage to keep them distinct.
_AUTO_VAR = re.compile(r'^(m\d+|_r\d+)$')


@dataclass
class Stage:
    """One stage of a :class:`QProgram`.

    ``mapping[k]`` is the physical wire logical qubit ``k`` occupies while the
    stage runs; for a permutation stage that is the mapping *after* it. ``ticks``
    is the ``(first, last)`` tick the stage occupies, set when the master graph
    is built (``None`` for a stage that takes no time).
    """
    index: int
    kind: str                       # 'circuit' or 'permutation'
    circuit: Circuit                # empty for a permutation stage
    mapping: tuple[int, ...]
    perm: tuple[int, ...] | None = None
    name: str | None = None
    visible: bool = True
    ticks: tuple[int, int] | None = None
    cross_inside: bool = False      # a permutation whose wires cross between identities on their old and new places

    def __str__(self) -> str:
        if self.name:
            return self.name
        if self.kind == 'permutation':
            return "perm{}".format(list(self.perm or ()))
        return "circuit({} gates)".format(len(self.circuit.gates))


class QProgram:
    """A quantum program as a sequence of stages on a hardware layout.

    Args:
        qubits: number of (logical, i.e. circuit) qubits.
        bits: number of classical bits every stage circuit uses.
        topology: optional hardware layout; when given, the mapping must send
            qubits to its nodes and permutations can be checked against it.
        mapping: initial logical-to-physical map ``{k: node}``; identity by default.
        gate_durations: per gate class/name durations forwarded to
            :func:`pyzx.circuit.graphparser.circuit_to_graph`; ``{}`` (default)
            gives a pure dependency layering.
        initial_states: ``{k: '0' | '+'}`` states to prepare on inputs before the
            first stage; other inputs stay open.
        prepare_when_used: prepare each of the ``initial_states`` in the first
            stage that uses its qubit instead of before the first stage, so a
            qubit used late has no wire until then (not an identity wire through
            the stages before). The map is the same.
    """

    def __init__(self, qubits: int, *, bits: int = 0,
                 topology: Topology | None = None,
                 mapping: Mapping[int, int] | None = None,
                 gate_durations: Mapping[Any, int] | None = None,
                 initial_states: Mapping[int, str] | None = None,
                 prepare_when_used: bool = False) -> None:
        if qubits < 1:
            raise ValueError("a program needs at least one qubit")
        self.qubits = qubits
        self.bits = bits
        self.topology = topology
        self.gate_durations: dict[Any, int] = dict(gate_durations) if gate_durations else {}
        self._mapping: list[int] = self._check_mapping(mapping)
        self._initial_states: dict[int, str] = {}
        for k, s in (initial_states or {}).items():
            if s not in ('0', '+'):
                raise ValueError("initial state of qubit {} must be '0' or '+', got {!r}".format(k, s))
            if not 0 <= k < qubits:
                raise ValueError("qubit {} out of range".format(k))
            self._initial_states[k] = s
        self._prepare_when_used = prepare_when_used
        self._stages: list[Stage] = []
        self.levels = LevelManager()
        self._graph: BaseGraph | None = None
        self._reduced: dict[Block, ReducedBlock] = {}    # see reduced_block

    # -- construction -------------------------------------------------------

    @classmethod
    def from_circuit(cls, circ: Circuit, per_gate: bool = False, **kwargs: Any) -> 'QProgram':
        """A program with ``circ`` as its only stage, or one stage per gate.

        ``per_gate=True`` reproduces the thesis model in which every gate is
        its own timestep; keyword arguments go to the constructor.
        """
        p = cls(circ.qubits, bits=circ.bits, **kwargs)
        if per_gate:
            for gate in circ.gates:
                c = Circuit(circ.qubits, bit_amount=circ.bits)
                c.add_gate(gate.copy())
                p.add_circuit(c, name=str(gate))
        else:
            p.add_circuit(circ)
        return p

    def add_circuit(self, circ: Circuit, name: str | None = None, physical: bool = False,
                    role: str | None = None) -> int:
        """Append a circuit stage; returns its stage index.

        By default the circuit acts on logical qubits. With ``physical=True`` its
        qubit indices are physical wires instead, and the gates are relabelled
        to the logical qubits currently sitting on those wires (the current
        mapping must then be a permutation of ``range(qubits)``) -- the natural
        way to write a protocol whose later stages refer to positions after a
        permutation.
        """
        if circ.qubits != self.qubits:
            raise ValueError("stage has {} qubits, program has {}".format(circ.qubits, self.qubits))
        if circ.bits != self.bits:
            raise ValueError("stage has {} bits, program has {}".format(circ.bits, self.bits))
        if physical:
            if sorted(self._mapping) != list(range(self.qubits)):
                raise ValueError("physical=True needs the mapping to be a permutation of the wires "
                                 "0..{}".format(self.qubits - 1))
            to_logical = [0] * self.qubits
            for k, p in enumerate(self._mapping):
                to_logical[p] = k
            relabelled = Circuit(self.qubits, bit_amount=self.bits)
            relabelled.add_circuit(circ, mask=to_logical)
            circ = relabelled
        st = Stage(len(self._stages), 'circuit', circ.copy(), tuple(self._mapping), name=name)
        return self._append(st, role)

    def quantum_graph(self) -> BaseGraph:
        """The master graph without the classical-bit wires (a copy).

        Classical bits are inert identity wires in the ZX-diagram (the outcomes
        themselves live in the phases), so dropping them does not change the
        quantum map; this is the graph to verify or reduce.
        """
        return self._without_classical(self.graph().copy())

    def _without_classical(self, g: BaseGraph) -> BaseGraph:
        """Remove the classical-bit wires (boundaries on logical "qubits" >= ``qubits``) from ``g`` in place."""
        ins, outs = list(g.inputs()), list(g.outputs())
        drop = []
        for b in ins + outs:
            k = get_logical_qubit(g, b)
            if k is not None and k >= self.qubits:
                drop.append(b)
        for b in drop:
            for w in list(g.neighbors(b)):
                if g.type(w) != VertexType.BOUNDARY and g.vertex_degree(w) == 1:
                    drop.append(w)              # a spider only on the classical wire
        drop_set = set(drop)
        g.set_inputs(tuple(b for b in ins if b not in drop_set))
        g.set_outputs(tuple(b for b in outs if b not in drop_set))
        g.remove_vertices(list(drop_set))
        return g

    def add_permutation(self, perm: Sequence[int] | Sequence[Sequence[int]], *,
                        cycles: bool = False, index_base: int = 0,
                        check_topology: bool = False, visible: bool = True,
                        cross_inside: bool = False, name: str | None = None) -> int:
        """Append a permutation stage; returns its stage index.

        ``perm`` is either one-line notation (``perm[k]`` is the logical qubit
        whose wire logical qubit ``k`` moves to) or, with ``cycles=True``, a
        list of cycles. ``index_base=1`` accepts 1-based indices. With
        ``check_topology=True`` the permutation must consist of disjoint swaps
        along edges of the topology (under the current mapping), i.e. be
        realisable without routing. ``visible=False`` makes the stage take no
        time and draw as plain crossing wires instead of identity spiders.
        ``cross_inside=True`` (with ``visible``) gives each wire that moves an
        identity on its old place too, one tick before the one on its new place,
        so the stage takes two ticks and its wires cross inside it: drawn on a
        time axis, the crossing lies between the stage's own ticks, not from
        the wire's last spider in the stage before. The map is the same.
        """
        one_line = self._to_one_line(perm, cycles, index_base)
        old = list(self._mapping)
        if check_topology:
            self._check_permutation_topology(one_line, old)
        new = [old[one_line[k]] for k in range(self.qubits)]
        st = Stage(len(self._stages), 'permutation', Circuit(self.qubits, bit_amount=self.bits),
                   tuple(new), perm=tuple(one_line), name=name, visible=visible,
                   cross_inside=cross_inside and visible)
        self._mapping = new
        return self._append(st)

    def _append(self, st: Stage, role: str | None = None) -> int:
        self._stages.append(st)
        self.levels.append_stage(st.name, role)
        self._graph = None
        self._reduced.clear()                # the master graph changes, so do the cut diagrams
        return st.index

    # -- mapping / topology -------------------------------------------------

    @property
    def mapping(self) -> tuple[int, ...]:
        """Current physical wire of every logical qubit (after the last stage)."""
        return tuple(self._mapping)

    def mapping_at(self, stage: int) -> tuple[int, ...]:
        return self._stages[stage].mapping

    def _check_mapping(self, mapping: Mapping[int, int] | None) -> list[int]:
        m = [mapping.get(k, k) for k in range(self.qubits)] if mapping else list(range(self.qubits))
        if len(set(m)) != self.qubits:
            raise ValueError("mapping must send distinct qubits to distinct wires")
        if self.topology is not None:
            missing = [p for p in m if p not in self.topology]
            if missing:
                raise ValueError("wires {} are not nodes of the topology".format(missing))
        return m

    def _to_one_line(self, perm: Sequence[Any], cycles: bool, index_base: int) -> list[int]:
        n = self.qubits
        if cycles:
            one_line = list(range(n))
            for cyc in perm:
                cyc = [int(c) - index_base for c in cyc]
                for a, b in zip(cyc, cyc[1:] + cyc[:1]):
                    one_line[a] = b
        else:
            one_line = [int(c) - index_base for c in perm]
        if sorted(one_line) != list(range(n)):
            raise ValueError("{} is not a permutation of 0..{}".format(one_line, n - 1))
        return one_line

    def _check_permutation_topology(self, one_line: list[int], old: list[int]) -> None:
        if self.topology is None:
            raise ValueError("check_topology requires a topology")
        for k, j in enumerate(one_line):
            if one_line[j] != k:
                raise ValueError("permutation {} is not a product of disjoint swaps".format(one_line))
            if j != k and not self.topology.are_adjacent(old[k], old[j]):
                raise ValueError("swap ({}, {}) is not along an edge of the topology "
                                 "(physical wires {}, {})".format(k, j, old[k], old[j]))

    # -- stages -------------------------------------------------------------

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages)

    @property
    def num_stages(self) -> int:
        return len(self._stages)

    def stage(self, index: int) -> Stage:
        return self._stages[index]

    def physical_qubits(self, stage: int) -> set[int]:
        """Physical wires the stage acts on."""
        st = self._stages[stage]
        if st.kind == 'permutation':
            before = self._stages[stage - 1].mapping if stage > 0 else st.mapping
            assert st.perm is not None
            return {before[k] for k in range(self.qubits) if st.perm[k] != k} | \
                   {st.mapping[k] for k in range(self.qubits) if st.perm[k] != k}
        return {st.mapping[k] for g in st.circuit.gates for k in used_qubits(g)}

    def stage_circuit(self, index: int) -> Circuit:
        """The circuit of a stage on the logical qubits (identity for a permutation)."""
        return self._stages[index].circuit.copy()

    # -- levels -------------------------------------------------------------

    def level_up(self, level: int, start: int, end: int, name: str | None = None,
                 role: str | None = None, rewrite: str | None = None) -> int:
        """Group blocks ``start..end`` of ``level`` into one; returns the new level.

        ``role`` says what the block is for ('encoder', 'syndrome extraction',
        'logical gate', 'injection', ...; see :data:`~zxqec.qprogram.levels.ROLES`);
        :meth:`summary` checks each block against its role. ``rewrite`` names
        how the block is simplified when levelled up ('gpf', 'full_reduce', ...;
        see :mod:`~zxqec.qprogram.rewrites` and :meth:`reduced_block`); ``None``
        only groups.
        """
        check_rewrite(rewrite)
        return self.levels.level_up(level, start, end, name, role, rewrite)

    def group_stages(self, groups: Sequence[tuple[Any, ...]], one_level: bool = False) -> int:
        """Level up from the stages in one call; returns the new level.

        ``groups`` lists ``(first_stage, last_stage, name, role, rewrite)``
        (``name``, ``role`` and ``rewrite`` optional) for consecutive,
        non-overlapping ranges of stages; stages not covered stay blocks of their own.
        By default each group is a :meth:`level_up` of its own, so the levels
        in between hold some of the groups and the last one all of them;
        ``one_level=True`` makes only that last level, level 1.
        """
        spans = sorted(((g[0], g[1], g[2] if len(g) > 2 else None, g[3] if len(g) > 3 else None,
                         g[4] if len(g) > 4 else None) for g in groups), key=lambda s: s[0])
        for (a0, a1, *_), (b0, _b1, *_) in zip(spans, spans[1:]):
            if b0 <= a1:
                raise ValueError("groups {}..{} and {}.. overlap".format(a0, a1, b0))
        for span in spans:
            check_rewrite(span[4])
            if not 0 <= span[0] <= span[1] < self.num_stages:
                raise IndexError("invalid stage range {}..{}".format(span[0], span[1]))
        if one_level:
            return self.levels.group(0, spans)
        level = 0
        for first, last, name, role, rewrite in reversed(spans):   # from the end, so indices do not shift
            level = self.levels.level_up(level, first, last, name, role, rewrite)
        return level

    def merge_blocks(self, level: int, i: int, j: int, name: str | None = None,
                     role: str | None = None, rewrite: str | None = None) -> int | None:
        """Merge two blocks of ``level`` if everything between them acts on other qubits."""
        check_rewrite(rewrite)
        return self.levels.merge_blocks(level, i, j, self._block_qubits, name, role, rewrite)

    def reduced_block(self, level: int, index: int) -> ReducedBlock:
        """A block's diagram after the rewrites of its level-ups (cached; classical wires left out).

        A stage is its cut diagram. A composite block is its children's diagrams
        (each rewritten if that child has a rewrite) glued along the qubit wires,
        then rewritten by its own rewrite, if any. With no rewrite anywhere below
        it, this is the same map as :meth:`block_graph`. The result also gives the
        detectors the rewrites removed (it equals the cut diagram, up to a scalar,
        on the outcomes that satisfy them), spider counts and times.
        """
        return reduce_block(self.levels.block(level, index),
                            lambda b: self._without_classical(self._subdiagram(set(b.stages))),
                            self._glue, self._reduced)

    def reduced_level(self, level: int) -> ReducedLevel:
        """The whole program with every block of ``level`` replaced by its rewritten diagram.

        The blocks' :meth:`reduced_block` diagrams glued in order along the qubit
        wires (classical wires left out), with the vertices that come from each
        block and every detector the blocks removed. With no rewrite at or below
        the level this is the same map as :meth:`quantum_graph`; otherwise it equals
        it, up to a scalar, on the outcomes that satisfy those detectors.
        """
        return reduce_level(level, [self.reduced_block(level, k) for k in range(self.levels.level_size(level))],
                            self._glue)

    def describe_reduced(self, level: int) -> str:
        """One line per block of ``level``: spiders before and after its rewrite, detectors removed."""
        lines = ["Level {} ({} blocks), rewritten:".format(level, self.levels.level_size(level))]
        for k in range(self.levels.level_size(level)):
            lines.append("  Block {}: {}".format(k, self.reduced_block(level, k)))
        return "\n".join(lines)

    def summary(self, level: int) -> Any:
        """One row per block of ``level``: its codes, logical action, measurements and checks.

        Returns a :class:`~zxqec.qprogram.summary.ProgramSummary`; ``print`` it for
        the table. This is the "level up" of the paper: from the physical stages to
        what each block does to the encoded information.
        """
        from .summary import summarize
        return summarize(self, level)

    def block_supports(self, level: int, index: int) -> Any:
        """The input and output supports of a block (the paper's Proposition 3.1), on the program's qubits.

        Returns a :class:`~zxqec.qprogram.borders.BlockSupports`: the code the block
        keeps (its input support) and what it can give out (its output support),
        read by :func:`~zxqec.codes.clifford_supports` (through the Clifford part
        for a block with non-Clifford phases).
        """
        from .borders import block_supports
        return block_supports(self, level, index)

    def check_borders(self, level: int) -> Any:
        """Do the blocks of ``level`` fit together? One verdict per border between two blocks.

        At each border the code the qubits arrive in (the output support of the
        program up to there) is compared with the code the next block keeps (its
        input support): ``same``, ``inside``, ``compatible`` (soft borders), or
        ``noncommuting``, ``never`` (hard), with the parities of outcomes that must
        be 0 there. Returns a :class:`~zxqec.qprogram.borders.BorderReport`; ``print``
        it for the table. See :mod:`~zxqec.qprogram.borders`.
        """
        from .borders import check_borders
        return check_borders(self, level)

    def _block_qubits(self, block: Block) -> set[int]:
        out: set[int] = set()
        for s in block.stages:
            out |= self.physical_qubits(s)
        return out

    def block(self, level: int, index: int) -> Block:
        return self.levels.block(level, index)

    def describe_level(self, level: int) -> str:
        return self.levels.describe(level, lambda s: str(self._stages[s]))

    def block_circuit(self, level: int, index: int) -> Circuit:
        """The circuit of a block: its stage circuits concatenated (on logical qubits)."""
        c = Circuit(self.qubits, bit_amount=self.bits)
        for s in self.levels.block(level, index).stages:
            c.add_circuit(self._stages[s].circuit)
        return c

    # -- graphs -------------------------------------------------------------

    def graph(self) -> BaseGraph:
        """The master space-time ZX-diagram of the whole program (cached)."""
        if self._graph is None:
            self._graph = self._build()
        return self._graph

    def stage_graph(self, index: int, classical: bool = True) -> BaseGraph:
        """The sub-diagram of a stage, cut out of the master graph.

        ``classical=False`` leaves out the classical-bit wires, as in
        :meth:`quantum_graph`.
        """
        g = self._subdiagram({index})
        return g if classical else self._without_classical(g)

    def block_graph(self, level: int, index: int, classical: bool = True) -> BaseGraph:
        """The sub-diagram of a block of a level, cut out of the master graph (see :meth:`stage_graph`)."""
        g = self._subdiagram(set(self.levels.block(level, index).stages))
        return g if classical else self._without_classical(g)

    def stages_graph(self, first: int, last: int, classical: bool = True) -> BaseGraph:
        """The sub-diagram of stages ``first`` to ``last``, cut out of the master graph (see :meth:`block_graph`)."""
        if not 0 <= first <= last < self.num_stages:
            raise ValueError("stages {}..{} are not in the program's {} stages".format(first, last, self.num_stages))
        g = self._subdiagram(set(range(first, last + 1)))
        return g if classical else self._without_classical(g)

    def prefix_graph(self, stage: int) -> BaseGraph:
        """The program cut after ``stage``: stages ``0..stage`` as one diagram, classical wires removed.

        Its inputs are the program's open inputs and its outputs are the qubits
        alive after ``stage``. ``stage = -1`` gives the bare open inputs.
        """
        if not -1 <= stage < self.num_stages:
            raise IndexError("no stage {} ({} stages)".format(stage, self.num_stages))
        if stage == -1:
            g = self._identity_graph()
            closed = [k for k in range(self.qubits) if k in self._initial_states]
            ins = [v for v in g.inputs() if get_logical_qubit(g, v) not in closed]
            outs = [v for v in g.outputs() if get_logical_qubit(g, v) not in closed]
            g.remove_vertices([v for v in g.vertices() if v not in ins and v not in outs])
            g.set_inputs(tuple(ins))
            g.set_outputs(tuple(outs))
            return g
        return self._without_classical(self._subdiagram(set(range(stage + 1))))

    def code_at(self, stage: int, generators: str = 'lightest', outcomes: str = 'earliest') -> Any:
        """The code the qubits are in after ``stage`` (question 1): a :class:`~zxqec.codes.StabilizerCode`.

        Read off the cut :meth:`prefix_graph`; qubits are labelled by their
        program (logical) index and carry their physical wire as ``positions``.
        Stabilizer signs are Boolean functions of the outcomes measured so far.
        ``generators`` is passed to :func:`~zxqec.codes.code_of` (``'lightest'``
        or ``'echelon'``). A check that several rounds measure has, in a run
        without faults, the same result each time (a detector says so); a sign
        that depends on these results is written in the earliest of them, or with
        ``outcomes='latest'`` in the latest one measured by ``stage``
        (:meth:`~zxqec.codes.StabilizerCode.signs_modulo` with the detectors of the
        cut). A sign fixed by the preparation stays ``+`` or ``-``. Outcomes are
        ordered by their names (``c[3]`` before ``c[12]``), so their numbers should
        follow the order of measurement.
        """
        if outcomes not in ('earliest', 'latest'):
            raise ValueError("outcomes must be 'earliest' or 'latest', not {!r}".format(outcomes))
        g = self.prefix_graph(stage)
        code = self._code(g, generators)
        if outcomes == 'latest':
            from ..gpf import reduce_gpf
            code = code.signs_modulo(reduce_gpf(g.copy()).detectors, latest=True)
        return code

    def measured_operators(self, stage: int) -> dict[str, Any]:
        """What each measurement of a circuit ``stage`` measures: a Pauli operator on the qubits entering the stage.

        For each result, the operator ``P`` (a :class:`~zxqec.codes.PauliString` on the
        program's logical qubits, with its sign) whose eigenvalue on the state entering the
        stage is ``(-1)`` to the result, in every run: the measured ``Z`` carried back
        through the stage's gates (:meth:`stage_circuit`; Clifford gates conjugate it, as
        Stim's ``PauliString.before`` does). A reset in the stage takes away the ``Z`` it
        fixes, and so does a qubit still in its initial state (``'0'``; for ``'+'``, the
        ``X``; a qubit not used by an earlier stage); any other part on such a qubit stays
        in ``P``. A result whose operator does not commute with a reset in the stage has no
        fixed operator and maps to ``None``; so, to be safe, does one whose operator meets an
        earlier measurement of the stage or a gate that is not Clifford (even where, as for a
        ``T`` the operator commutes with, a fixed operator would exist). Keys are the
        results' names, as in the program's diagram. For a round of checks, these are the
        checks it measures, each with the result that reads it.
        """
        import stim

        from ..codes.pauli import PauliString
        from .program import _AUTO_VAR as auto

        st = self._stages[stage]
        if st.kind != 'circuit':
            return {}
        n = self.qubits
        used: set[int] = set()
        for j in range(stage):
            if self._stages[j].kind == 'circuit':
                for gate in self._stages[j].circuit.gates:
                    used |= set(used_qubits(gate))
        names = {'CNOT': 'CX', 'CZ': 'CZ', 'SWAP': 'SWAP', 'HAD': 'H', 'NOT': 'X', 'Z': 'Z', 'Y': 'Y'}

        def instruction(gate: Gate) -> str | None:
            kind = type(gate).__name__
            if kind == 'S':
                return 'S_DAG {}'.format(gate.target) if getattr(gate, 'adjoint', False) else 'S {}'.format(gate.target)
            if kind not in names:
                return None
            qubits = (gate.control, gate.target) if hasattr(gate, 'control') else (gate.target,)
            return '{} {}'.format(names[kind], ' '.join(str(q) for q in qubits))

        def name_of(gate: Gate) -> str:
            if gate.result_symbol is not None:
                sym = gate.result_symbol
            elif gate.result_bit is not None:
                sym = 'c[{}]'.format(gate.result_bit)
            else:
                sym = 'm{}'.format(gate.target)
            return 's{}_{}'.format(stage, sym.lstrip('_')) if auto.match(sym) else sym

        gates = list(st.circuit.gates)
        out: dict[str, Any] = {}
        for i, gate in enumerate(gates):
            if type(gate).__name__ != 'Measurement':
                continue
            p: Any = stim.PauliString(n)
            p[gate.target] = 'Z'
            for earlier in reversed(gates[:i]):
                kind = type(earlier).__name__
                if kind == 'Reset':
                    letter = p[earlier.target]
                    if letter in (1, 2):                # X or Y on a fresh |0>: no fixed result
                        p = None
                        break
                    p[earlier.target] = 0               # Z on |0> reads +1
                elif kind == 'Measurement':
                    if p[earlier.target] != 0:
                        p = None
                        break
                else:
                    op = instruction(earlier)
                    if op is None:
                        p = None
                        break
                    p = p.before(stim.Circuit(op))
            if p is not None:
                for k, state in self._initial_states.items():
                    if k not in used and p[k] == (3 if state == '0' else 1):
                        p[k] = 0                        # the Z of a fresh |0>, the X of a fresh |+>: +1
            if p is None:
                out[name_of(gate)] = None
                continue
            xs, zs = p.to_numpy()
            sign = 0 if p.sign == 1 else 1
            out[name_of(gate)] = PauliString.from_arrays(xs.astype(int), zs.astype(int), sign)
        return out

    @staticmethod
    def _code(g: BaseGraph, generators: str = 'lightest') -> Any:
        from ..codes import code_of

        def position(b: Any) -> int:
            # where the qubit's last vertex before the cut sits; a cut's boundary itself is
            # drawn at the next vertex, which after a permutation is already on the new wire
            (w,) = list(g.neighbors(b))
            return int(g.qubit(w) // 1) if g.type(w) != VertexType.BOUNDARY else int(g.qubit(b) // 1)
        return code_of(g, labels=[get_logical_qubit(g, b) for b in g.outputs()],
                       positions=[position(b) for b in g.outputs()], generators=generators)

    def logical_action(self, level: int | None = None, index: int | None = None) -> Any:
        """What a block -- or, without arguments, the whole program -- does to the encoded qubits.

        Question 2 of the paper. The code before the block is read off the program
        cut just before its first stage; the code after it off that cut followed by
        the block itself (so a merged block is not confused by the stages it was
        slid past). Returns a :class:`~zxqec.codes.LogicalAction`, whose
        :meth:`~zxqec.codes.LogicalAction.verdict` answers question 3. For a block,
        the detectors of the whole program on outcomes outside the block restrict
        its classes of runs to those the program can produce
        (:func:`~zxqec.codes.logical_action`).
        """
        from ..codes import logical_action
        from ..codes.logical import glue
        from ..gpf import reduce_gpf
        context: list[Any] = []
        if level is None:
            block_g, first = self.quantum_graph(), 0
        else:
            if index is None:
                raise ValueError("give both level and index, or neither")
            block_g = self.block_graph(level, index, classical=False)
            first = self.levels.block(level, index).first
            context = reduce_gpf(self.quantum_graph()).detectors
        before = self.prefix_graph(first - 1)
        return logical_action(block_g, self._code(before), self._code(glue(before, block_g)), context=context)

    def measurement_report(self, level: int | None = None, index: int | None = None,
                           context: bool = True, **kwargs: Any) -> Any:
        """What happens to every measurement of the program, or of one block of a level.

        Returns a :class:`~zxqec.gpf.MeasurementReport`: every outcome
        classified as part of the Pauli frame, fixed by a detector, tied to
        other outcomes or gauge, together with the detectors of the diagram and
        the outcome-dependent Pauli frame.

        With ``level`` and ``index``, only the measurements of that block are
        listed. By default they are classified **in the context of the whole
        program**, which is what makes them deterministic: a check is fixed
        because of how the state was prepared, or tied to a measurement in
        another block. ``context=False`` analyses the block's own sub-diagram
        instead, where the input state is arbitrary and no outcome is
        deterministic -- the right view for asking what the block does as a map.
        """
        from ..gpf import boolean_variables, measurement_report
        if level is None:
            return measurement_report(self.quantum_graph(), **kwargs)
        if index is None:
            raise ValueError("give both level and index, or neither")
        block = self.block_graph(level, index, classical=False)
        if not context:
            return measurement_report(block, **kwargs)
        report = measurement_report(self.quantum_graph(), **kwargs)
        return report.restrict(boolean_variables(block),
                               scope="block {} of level {} ({})".format(index, level,
                                                                        self.block(level, index)))

    def time_extent(self) -> tuple[int, int] | None:
        return time_extent(self.graph())

    def metrics(self) -> dict[str, int]:
        """Space-time cost metrics of the master graph (see :func:`pyzx.spacetime.spacetime_metrics`)."""
        return spacetime_metrics(self.graph())

    def draw(self, **kwargs: Any) -> Any:
        """Draw the master graph with :func:`pyzx.draw` (``show_time=True`` shows the schedule)."""
        import pyzx
        return pyzx.draw(self.graph(), **kwargs)

    def _subdiagram(self, stages: set[int]) -> BaseGraph:
        g = self.graph()
        ins = set(g.inputs())
        n = self.num_stages
        lo, hi = min(stages), max(stages)

        def key(v: Any) -> float:
            # Stages strictly between the block's first and last that are not
            # part of it (a merged block) act on other qubits and are ordered
            # after the block, as if slid out of the way.
            s = get_stage(g, v)
            if s is None:
                return -1 if v in ins else n
            if lo < s < hi and s not in stages:
                return hi + 0.5
            return s

        def keep(v: Any) -> bool:
            return g.type(v) != VertexType.BOUNDARY and get_stage(g, v) in stages

        return induced_subdiagram(g, keep, key)

    # -- building the master graph ------------------------------------------

    def _build(self) -> BaseGraph:
        master: BaseGraph | None = None
        live = set(range(self.qubits))       # logical wires that currently have an output
        if self._prepare_when_used:          # prepared where first used: no wire before that
            live -= set(self._initial_states)
        next_tick = 0
        for st in self._stages:
            sg = self._stage_graph(st, live, next_tick)
            ext = time_extent(sg)
            if ext is None:
                st.ticks = None
            else:
                st.ticks = ext
                next_tick = ext[1] + 1
            if master is None:
                master = sg
            else:
                self._glue(master, sg)
            live = set()
            for v in master.outputs():
                k = get_logical_qubit(master, v)
                if k is not None and k < self.qubits:
                    live.add(k)
        if master is None:
            master = self._identity_graph()
        return master

    def _identity_graph(self) -> BaseGraph:
        g = Graph()
        ins, outs = [], []
        for k in range(self.qubits):
            p = self._mapping[k]
            i = g.add_vertex(VertexType.BOUNDARY, p, 0)
            o = g.add_vertex(VertexType.BOUNDARY, p, 1)
            set_logical_qubit(g, i, k)
            set_logical_qubit(g, o, k)
            g.add_edge((i, o))
            ins.append(i)
            outs.append(o)
        g.set_inputs(tuple(ins))
        g.set_outputs(tuple(outs))
        return g

    def _classical_wire(self, bit: int) -> int:
        """Physical coordinate of classical bit wire ``bit`` (drawn below the qubits)."""
        top = max(self._mapping) if self.topology is None else max(self.topology.nodes)
        return top + 1 + bit

    def _stage_graph(self, st: Stage, live: set[int], start_tick: int) -> BaseGraph:
        """The graph of one stage: physical coordinates, tagged and shifted in time."""
        if st.kind == 'permutation':
            g = self._permutation_graph(st, live)
        else:
            g = self._circuit_stage_graph(st, live)
            self._to_physical(g, st)
        for v in g.vertices():
            if g.type(v) != VertexType.BOUNDARY:
                set_stage(g, v, st.index)
        shift_timesteps(g, start_tick)
        self._rename_auto_vars(g, st.index)
        return g

    def _to_physical(self, g: BaseGraph, st: Stage) -> None:
        """Record the logical qubit of every vertex and move it to its physical wire.

        ``circuit_to_graph`` puts vertices at qubit coordinate ``k`` (logical
        qubit ``k``; multi-qubit gates may use ``k + 0.5``) and classical bit
        ``b`` at ``qubits + b``.
        """
        n = self.qubits
        for v in g.vertices():
            q = g.qubit(v)
            k = int(q // 1)
            frac = q - k
            set_logical_qubit(g, v, k)
            if k < n:
                g.set_qubit(v, st.mapping[k] + frac)
            else:
                g.set_qubit(v, self._classical_wire(k - n) + frac)

    def _circuit_stage_graph(self, st: Stage, live: set[int]) -> BaseGraph:
        n = self.qubits
        c = st.circuit.copy()
        init = [False] * n
        strip: list[int] = []
        first_gate: dict[int, Any] = {}
        for gate in c.gates:
            for k in used_qubits(gate):
                first_gate.setdefault(k, gate)
        for k, state in self._initial_states.items():
            if (self._first_use(k) if self._prepare_when_used else 0) != st.index:
                continue
            init[k] = True
            if state == '+':
                c.gates.insert(0, HAD(k))
            elif isinstance(first_gate.get(k), Reset):
                c.gates.remove(first_gate[k])   # resetting a fresh |0> is a no-op
        for k in range(n):
            if k in live or init[k]:
                continue
            # the wire was measured in an earlier stage
            if k not in first_gate:
                strip.append(k)
            elif isinstance(first_gate[k], Reset):
                init[k] = True
                c.gates.remove(first_gate[k])       # the |0> preparation replaces the reset
            else:
                raise ValueError("qubit {} was measured before stage {} and is reused by {} "
                                 "without a Reset".format(k, st.index, first_gate[k]))
        durations = dict(self.gate_durations)
        # a conditional non-Pauli rotation as ParityControlled writes one, taking the time of a ConditionalGate
        durations[_ConditionalRotation] = durations.get(ConditionalGate, durations.get('ConditionalGate', 0))
        c.gates = _grouped([_gadget_form(gate) for gate in c.gates], durations)
        g = circuit_to_graph(c, initialize_qubits=init if any(init) else None, gate_durations=durations)
        # drop the wires of dead qubits the stage does not touch
        if strip:
            ins = list(g.inputs())
            outs = list(g.outputs())
            for k in strip:
                i = next(v for v in ins if g.qubit(v) == k)
                o = next(iter(g.neighbors(i)))
                assert g.type(o) == VertexType.BOUNDARY and o in outs
                ins.remove(i)
                outs.remove(o)
                g.remove_vertices([i, o])
            g.set_inputs(tuple(ins))
            g.set_outputs(tuple(outs))
        return g

    def _first_use(self, k: int) -> int | None:
        """The first stage whose circuit uses qubit ``k`` (``None`` if none does)."""
        return next((st.index for st in self._stages if st.kind == 'circuit'
                     and any(k in used_qubits(g) for g in st.circuit.gates)), None)

    def _permutation_graph(self, st: Stage, live: set[int]) -> BaseGraph:
        """Wires from the old physical positions of the live qubits to the new ones.

        With ``visible=True`` each wire carries a phase-free Z spider on its new
        position (an identity that occupies one tick); otherwise the boundaries
        are wired directly. With ``cross_inside`` a wire that moves also carries
        one on its old position, a tick earlier. Classical bit wires pass
        straight through.
        """
        assert st.perm is not None
        old = self._stages[st.index - 1].mapping if st.index > 0 else st.mapping
        g = Graph()
        ins, outs = [], []
        wires = [(k, old[k], st.mapping[k]) for k in range(self.qubits) if k in live]
        wires += [(self.qubits + b, self._classical_wire(b), self._classical_wire(b))
                  for b in range(self.bits)]
        for k, p_old, p_new in wires:
            i = g.add_vertex(VertexType.BOUNDARY, p_old, 0)
            if st.visible and k < self.qubits:
                before = i
                tick = 0
                if st.cross_inside:
                    if p_old != p_new:      # an identity on the old place: the wire crosses after it
                        a = g.add_vertex(VertexType.Z, p_old, 1)
                        set_timestep(g, a, 0)
                        set_delay(g, a, 0)
                        set_logical_qubit(g, a, k)
                        g.add_edge((i, a))
                        before = a
                    tick = 1
                m = g.add_vertex(VertexType.Z, p_new, 1 + tick)
                set_timestep(g, m, tick)
                set_delay(g, m, 0)
                set_logical_qubit(g, m, k)
                g.add_edge((before, m))
                o = g.add_vertex(VertexType.BOUNDARY, p_new, 2 + tick)
                g.add_edge((m, o))
            else:
                o = g.add_vertex(VertexType.BOUNDARY, p_new, 1)
                g.add_edge((i, o))
            set_logical_qubit(g, i, k)
            set_logical_qubit(g, o, k)
            ins.append(i)
            outs.append(o)
        g.set_inputs(tuple(ins))
        g.set_outputs(tuple(outs))
        return g

    @staticmethod
    def _rename_auto_vars(g: BaseGraph, stage: int) -> None:
        names = set()
        for v in g.vertices():
            ph = g.phase(v)
            if hasattr(ph, 'free_vars'):
                names |= {var.name for var in ph.free_vars()}
        fresh = {nm: "s{}_{}".format(stage, nm.lstrip('_')) for nm in names if _AUTO_VAR.match(nm)}
        if fresh:
            g.substitute_variables({nm: new_var(new, True, g.var_registry) for nm, new in fresh.items()},
                                   in_place=True)
            for nm in fresh:
                g.var_registry.types.pop(nm, None)
            for v in g.vertices():
                sym = g.vdata(v, 'result_symbol', None)
                if sym in fresh:
                    g.set_vdata(v, 'result_symbol', fresh[sym])

    def _glue(self, master: BaseGraph, sg: BaseGraph) -> None:
        """Append stage graph ``sg`` to ``master``, plugging wires by logical qubit."""
        m_out = {get_logical_qubit(master, v): v for v in master.outputs()}
        s_in = {get_logical_qubit(sg, v): v for v in sg.inputs()}
        plugged = {v for k, v in s_in.items() if k in m_out}

        maxr = max((master.row(v) for v in master.vertices()
                    if master.type(v) != VertexType.BOUNDARY), default=0)
        minr = min((sg.row(v) for v in sg.vertices()
                    if sg.type(v) != VertexType.BOUNDARY), default=0)
        offset = maxr - minr + 1

        master.scalar.mult_with_scalar(sg.scalar)
        for name in sg.var_registry.vars():
            master.var_registry.set_type(name, sg.var_registry.get_type(name))

        vtab: dict[Any, Any] = {}
        for v in sg.vertices():
            if v in plugged:
                continue
            w = master.add_vertex(sg.type(v), phase=sg.phase(v), qubit=sg.qubit(v),
                                  row=offset + sg.row(v), ground=sg.is_ground(v))
            master.set_vdata_dict(w, sg.vdata_dict(v))
            vtab[v] = w
        for e in sg.edges():
            s, t = sg.edge_st(e)
            if s in plugged or t in plugged:
                continue
            master.add_edge((vtab[s], vtab[t]), sg.edge_type(e))

        for k, i in s_in.items():
            if k not in m_out:
                continue
            o = m_out[k]
            no = next(iter(master.neighbors(o)))
            ni = next(iter(sg.neighbors(i)))
            et = (EdgeType.HADAMARD
                  if master.edge_type(master.edge(no, o)) != sg.edge_type(sg.edge(i, ni))
                  else EdgeType.SIMPLE)
            master.remove_vertex(o)
            master.add_edge((no, vtab[ni]), et)

        inputs = list(master.inputs()) + [vtab[v] for k, v in s_in.items() if k not in m_out]
        outputs = [v for v in master.outputs() if get_logical_qubit(master, v) not in s_in]
        outputs += [vtab[v] for v in sg.outputs()]
        master.set_inputs(tuple(inputs))
        master.set_outputs(tuple(outputs))
        master.rebind_variables_to_registry()
