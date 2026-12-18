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

"""Circuit-level noise of a program or of a Stim file, on top of :func:`~zxqec.qprogram.error_formulas`.

:func:`program_noise` places the noise on any program that :func:`~zxqec.qprogram.error_formulas`
reads, with the time steps and rules of :func:`~zxqec.qprogram.circuit_distance`; no file is
needed. :func:`circuit_noise` reads the noise lines of a circuit file instead, as the published
cultivation circuits write them, and :func:`uniform_noise` writes such lines into a file.

:func:`~zxqec.qprogram.error_formulas` puts a switch after every gate and reset. Published
circuits use *uniform circuit noise* (Gidney, Shutty and Jones, arXiv:2409.17595), which
also has errors on qubits that wait and on measurement results. Their files write it out:

=====================  ==========================================================
after a CNOT           one of the 15 two-qubit Paulis, ``p/15`` each (``DEPOLARIZE2``)
after a one-qubit gate ``X``, ``Y`` or ``Z``, ``p/3`` each (``DEPOLARIZE1``)
on a waiting qubit     ``X``, ``Y`` or ``Z``, ``p/3`` each, once per time step (``DEPOLARIZE1``)
after a reset          the other state: ``X`` after ``R``, ``Z`` after ``RX`` (``X_ERROR``, ``Z_ERROR``)
at a measurement       the result is flipped (``M(p)``, ``MX(p)``)
=====================  ==========================================================

:func:`circuit_noise` reads these lines: each target is one :class:`NoiseLocation`, with its
probability and its faults. A file without noise lines gets them from :func:`uniform_noise`,
which applies the same rules to each time step (the operations between two ``TICK`` lines).

**No new switches are needed.** Nothing acts on a qubit between an operation and the next one,
so an error on a waiting qubit is the same Pauli right after the operation before. A flipped
result is an ``X`` right before the measurement (for ``MX``, after its Hadamard), as long as the
qubit is reset before it is used again; otherwise :func:`circuit_noise` refuses. An error on a
qubit that is reset next, or never used again and not an output, does nothing. Each fault is
therefore a pattern on the places of *one* gate, so ``k`` faults of this noise do what at most
``k`` faults after gates do: a fault distance found with
:meth:`ErrorFormulas.lowest_wrong <zxqec.qprogram.ErrorFormulas.lowest_wrong>` cannot become
smaller. The number of wrong sets and every rate do change, because many more locations lead
to the same signature; :class:`CircuitNoise` counts them.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from .faults import ErrorFormulas
from .stim_text import Instruction, StimCircuit, _gates, parse_stim

__all__ = ['NoiseLocation', 'CircuitNoise', 'circuit_noise', 'program_noise', 'uniform_noise']

_KINDS = ('gate', 'idle', 'reset', 'measurement')
_LETTERS = {'DEPOLARIZE1': 'XYZ', 'X_ERROR': 'X', 'Y_ERROR': 'Y', 'Z_ERROR': 'Z'}


@dataclass(frozen=True)
class NoiseLocation:
    """One place of the circuit noise: one target (a pair for ``DEPOLARIZE2``) of one noise line."""
    index: int
    channel: str                                    #: the name in the file; ``'M'`` or ``'MX'`` for a flipped result
    kind: str                                       #: ``'gate'``, ``'idle'``, ``'reset'`` or ``'measurement'``
    qubits: tuple[int, ...]
    p: float                                        #: the probability of a fault here
    letters: tuple[str, ...]                        #: its faults, equally likely, e.g. ``('X', 'Y', 'Z')``
    faults: tuple[dict[int, str], ...]              #: the same as patterns of :class:`ErrorFormulas`; ``()``: no effect
    where: str                                      #: the operation it belongs to, in words

    def __str__(self) -> str:
        return '{} on qubit{} {} ({}, p = {:g})'.format(self.kind, 's' * (len(self.qubits) > 1),
                                                         ' '.join(map(str, self.qubits)), self.where, self.p)


@dataclass
class CircuitNoise:
    """The noise of a program (:func:`program_noise`) or of a circuit file (:func:`circuit_noise`), as faults of
    its :class:`ErrorFormulas`."""
    formulas: ErrorFormulas
    locations: list[NoiseLocation]
    _masks: list[list[int]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._masks = [[self.formulas.mask(e) for e in loc.faults] for loc in self.locations]

    # -- counting -------------------------------------------------------------------------

    def counts(self) -> dict[str, tuple[int, int, int]]:
        """Per kind: ``(locations, faults, locations whose faults do nothing)``."""
        out = {}
        for kind in _KINDS:
            of = [loc for loc in self.locations if loc.kind == kind]
            out[kind] = (len(of), sum(len(loc.letters) for loc in of), sum(not loc.faults for loc in of))
        return out

    def describe(self) -> str:
        """The counts as a table."""
        rows = ['{:12s} {:>9s} {:>7s} {:>11s}'.format('kind', 'locations', 'faults', 'no effect')]
        total = [0, 0, 0]
        for kind, numbers in self.counts().items():
            rows.append('{:12s} {:9d} {:7d} {:11d}'.format(kind, *numbers))
            total = [a + b for a, b in zip(total, numbers)]
        return '\n'.join(rows + ['{:12s} {:9d} {:7d} {:11d}'.format('total', *total)])

    # -- fault distance -------------------------------------------------------------------

    def _by_mask(self) -> dict[int, list[tuple[int, int]]]:
        """Signature -> the faults ``(location, number)`` that have it."""
        out: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for i, masks in enumerate(self._masks):
            for j, m in enumerate(masks):
                out[m].append((i, j))
        return dict(out)

    def _wrong(self, weight: int) -> Iterator[tuple[int, list[tuple[tuple[int, int], ...]]]]:
        """The wrong sets of ``weight`` faults at distinct locations, by signature."""
        by = self._by_mask()
        found: dict[int, list[tuple[tuple[int, int], ...]]] = defaultdict(list)
        for combo in itertools.combinations_with_replacement(sorted(by), weight):
            m = 0
            for k in combo:
                m ^= k
            if self.formulas._verdict(m) != 'wrong':
                continue
            groups = [(by[k], len(list(same))) for k, same in itertools.groupby(combo)]
            for parts in itertools.product(*(itertools.combinations(faults, n) for faults, n in groups)):
                chosen = tuple(sorted(f for part in parts for f in part))
                if len({i for i, _j in chosen}) == weight:
                    found[m].append(chosen)
        yield from found.items()

    def lowest_wrong(self, max_weight: int = 2) -> tuple[int | None, dict[int, list[tuple[tuple[int, int], ...]]]]:
        """The fewest faults (at most ``max_weight``) that are wrong, and those sets by signature.

        Every set of 1, 2, ... faults at distinct locations is decided, once per
        signature, until a weight has a wrong one. A set is a tuple of
        ``(location, number of its fault)``; :meth:`explain` puts it in words and
        :meth:`pattern` makes it a pattern for :class:`ErrorFormulas`.
        ``(None, {})`` if no set up to ``max_weight`` is wrong.
        """
        for w in range(1, max_weight + 1):
            found = dict(self._wrong(w))
            if found:
                return w, found
        return None, {}

    def pattern(self, chosen: tuple[tuple[int, int], ...]) -> dict[int, str]:
        """The faults of a set together, as one pattern of errors of :class:`ErrorFormulas`."""
        xz: dict[int, int] = defaultdict(int)
        bits = {'X': 1, 'Z': 2, 'Y': 3}
        for i, j in chosen:
            for place, letter in self.locations[i].faults[j].items():
                xz[place] ^= bits[letter]
        return {place: {1: 'X', 2: 'Z', 3: 'Y'}[b] for place, b in sorted(xz.items()) if b}

    def explain(self, chosen: tuple[tuple[int, int], ...]) -> str:
        """A set of faults in words, e.g. ``'X: idle on qubit 3 (after CNOT 3 1, p = 0.001)'``."""
        return '; '.join('{}: {}'.format(self.locations[i].letters[j], self.locations[i]) for i, j in chosen)

    # -- rates ----------------------------------------------------------------------------

    def no_fault(self) -> float:
        """The probability that a run has no fault, leaving out the locations whose faults do nothing."""
        return math.prod(1.0 - loc.p for loc, masks in zip(self.locations, self._masks) if masks)

    def probability(self, sets: Any, outcome: str | None = None) -> float:
        """The probability that the faults of a run are exactly one of ``sets`` (as :meth:`lowest_wrong` gives them).

        As in :meth:`series`, locations whose faults do nothing are left out: a run with one of
        the sets and such a fault ends in the same way, and it is counted.

        With ``outcome`` (``'caught'``, ``'harmless'`` or ``'wrong'``), each set counts with
        its share of that end (:meth:`ErrorFormulas.outcomes`); with ``'logical error'``, with
        the probability that the run is kept and found in the wrong logical state
        (:meth:`ErrorFormulas.logical_error`). For the wrong sets this is the leading term:
        sets with more faults add higher powers of ``p``.
        """
        if outcome not in (None, 'caught', 'harmless', 'wrong', 'logical error'):
            raise ValueError("outcome is 'caught', 'harmless', 'wrong' or 'logical error', not {!r}".format(outcome))
        none, total = self.no_fault(), 0.0
        chosen = [c for of in sets.values() for c in of] if isinstance(sets, dict) else list(sets)
        for c in chosen:
            m, term = 0, none
            for i, j in c:
                loc = self.locations[i]
                m ^= self._masks[i][j]
                term *= loc.p / len(loc.letters) / (1.0 - loc.p)
            if outcome is not None:
                shares = self.formulas._outcomes(m)
                term *= self.formulas._logical_error(m) if outcome == 'logical error' else shares[outcome]
            total += term
        return total

    def series(self, max_faults: int = 2) -> list[tuple[Any, Any]]:
        """``[(a_0, e_0), (a_1, e_1), ...]``: how often a run is kept, and kept with a logical error, by number of faults.

        For noise of one strength ``p`` at every location, with ``x = p/(1 - p)`` and ``n`` the
        number of locations that can do something, a run is kept with probability
        ``(1 - p)^n (a_0 + a_1 x + a_2 x^2 + ...)`` and kept with a logical error
        (:meth:`ErrorFormulas.logical_error`) with probability ``(1 - p)^n (e_0 + e_1 x + ...)``; the
        logical error rate is their quotient. ``a_k`` and ``e_k`` sum over all sets of ``k``
        faults, one signature at a time, and are exact fractions when the shares are (else
        floats). These are the raw coefficients of Wan and Zapirain (arXiv:2609.18922,
        Tables 7 and 8). At most two faults.
        """
        if max_faults not in (0, 1, 2):
            raise ValueError("series: max_faults is 0, 1 or 2")
        live = [(Fraction(1, len(loc.letters)), masks) for loc, masks in zip(self.locations, self._masks) if masks]
        one: dict[int, Fraction] = defaultdict(Fraction)
        for weight, masks in live:
            for m in masks:
                one[m] += weight
        levels: list[dict[int, Fraction]] = [{0: Fraction(1)}, one]
        if max_faults == 2:
            two: dict[int, Fraction] = defaultdict(Fraction)         # ordered pairs, then minus those at one location
            for (a, wa), (b, wb) in itertools.combinations_with_replacement(one.items(), 2):
                two[a ^ b] += wa * wb * (1 if a == b else 2)
            for weight, masks in live:
                for a, b in itertools.product(masks, repeat=2):
                    two[a ^ b] -= weight * weight
            levels.append({m: w / 2 for m, w in two.items() if w})
        out = []
        for level in levels[:max_faults + 1]:
            kept: Any = Fraction(0)
            wrong: Any = Fraction(0)
            for m, w in level.items():
                if self.formulas._verdict(m) == 'caught':
                    continue
                kept += w * (1 if not m & self.formulas._t_bits else _exact(1.0 - self.formulas._outcomes(m)['caught']))
                if self.formulas._verdict(m) == 'wrong':
                    wrong += w * _exact(self.formulas._logical_error(m))
            out.append((kept, wrong))
        return out

    def sample(self, shots: int, seed: int | None = None) -> dict[str, int]:
        """Draw the faults of ``shots`` runs and count how they end: ``{'caught', 'harmless', 'wrong'}``.

        As :meth:`ErrorFormulas.sample`, with the locations, faults and probabilities of
        the circuit file. No state is simulated.
        """
        rng = random.Random(seed)
        live = [(loc.p, len(loc.letters), masks) for loc, masks in zip(self.locations, self._masks) if masks]
        counts = {'caught': 0, 'harmless': 0, 'wrong': 0}
        for _ in range(shots):
            m = 0
            for p, n, masks in live:
                if rng.random() < p:
                    m ^= masks[rng.randrange(n)]
            verdict = self.formulas._verdict(m)
            if verdict != 'caught' and m & self.formulas._t_bits:
                shares, r = self.formulas._outcomes(m), rng.random()
                verdict = ('caught' if r < shares['caught'] else
                           'harmless' if r < shares['caught'] + shares['harmless'] else 'wrong')
            counts[verdict] += 1
        return counts


def _exact(share: float) -> Any:
    """``share`` as a fraction with a small denominator, when it is one up to rounding."""
    f = Fraction(share).limit_denominator(1024)
    return f if abs(float(f) - share) < 1e-9 else share


def _fed(ins: Instruction) -> bool:
    """A Pauli fed forward from a result (``CX rec[-1] 3``): bookkeeping, no time step and no noise."""
    return ins.name in ('CX', 'CNOT', 'CZ') and any(t.startswith('c[') for t in ins.targets)


def circuit_noise(formulas: ErrorFormulas, circuit: str | StimCircuit) -> CircuitNoise:
    """The noise lines of ``circuit`` as faults of ``formulas``.

    ``formulas`` is :func:`~zxqec.qprogram.error_formulas` of the program that
    :func:`~zxqec.qprogram.program_from_stim` makes from the same circuit (all stages noisy).
    The module docstring says which lines are read and why every fault is a pattern on the
    places of one gate. Raises ``ValueError`` when the program is not that of the circuit or the
    circuit has no noise, and ``NotImplementedError`` for noise that is not covered.
    """
    circ = circuit if isinstance(circuit, StimCircuit) else parse_stim(circuit)
    if not circ.noise and not any(ins.name in ('M', 'MX', 'MPP') and ins.args for ins in circ.instructions):
        raise ValueError("circuit_noise: the circuit has no noise lines; uniform_noise adds them")
    flat = [(st.index, j, g) for st in formulas.program.stages for j, g in enumerate(st.circuit.gates)]
    place = {(pl.stage, pl.gate, pl.qubit): pl.index for pl in formulas.places}

    # each operation of the file with the qubits it touches and, per qubit, its last place (None for a measurement)
    ops: list[tuple[int, str, tuple[int, ...], dict[int, int | None], dict[int, int | None]]] = []
    at, bit, helper = 0, 0, circ.qubits
    for n, ins in enumerate(circ.instructions):
        gates = _gates(ins, bit, helper)
        if ins.name in ('M', 'MX', 'MPP'):
            bit += len(ins.targets)
        if ins.name == 'MPP':
            helper += len(ins.targets)
        for g in gates:
            if at >= len(flat) or str(flat[at][2]) != str(g):
                raise ValueError("circuit_noise: the formulas are not those of this circuit's program")
            stage, j, _ = flat[at]
            at += 1
            qs = tuple(dict.fromkeys([getattr(g, a) for a in ('control',) if hasattr(g, a)] + [g.target]))
            if not _is_measurement(g) and any((stage, j, q) not in place for q in qs):
                raise ValueError("circuit_noise: error_formulas was given stages without faults")
            ops.append((n, ins.name, qs, {q: None if _is_measurement(g) else place[stage, j, q] for q in qs}, {}))
    if at != len(flat):
        raise ValueError("circuit_noise: the formulas are not those of this circuit's program")

    timeline: dict[int, list[int]] = defaultdict(list)             # qubit -> its operations, in order
    for k, op in enumerate(ops):
        for q in op[2]:
            timeline[q].append(k)
    outputs = set(formulas.frame)

    def around(q: int, n: int) -> tuple[int | None, int | None]:
        """The operation on ``q`` before instruction ``n`` of the file, and the next one."""
        ks = timeline[q]
        before = [k for k in ks if ops[k][0] < n]
        return (before[-1] if before else None), (ks[len(before)] if len(before) < len(ks) else None)

    def is_reset(k: int | None) -> bool:
        return k is not None and ops[k][1] in ('R', 'RX')

    def pauli(q: int, n: int) -> int | None:
        """The place where a Pauli on ``q`` before instruction ``n`` can be put; None when it does nothing."""
        k, after = around(q, n)
        if is_reset(after) or (after is None and q not in outputs):
            return None
        if k is None or ops[k][3][q] is None:
            raise NotImplementedError("circuit_noise: an error on qubit {} {}, and no reset follows".format(
                q, 'before its first operation' if k is None else 'after its measurement'))
        return ops[k][3][q]

    def words(k: int | None) -> str:
        return 'before its first operation' if k is None else 'after {} {}'.format(
            ops[k][1], ' '.join(map(str, ops[k][2])))

    out: list[NoiseLocation] = []

    def add(channel: str, kind: str, qubits: tuple[int, ...], p: float, letters: tuple[str, ...],
            faults: list[dict[int, str]], where: str) -> None:
        out.append(NoiseLocation(len(out), channel, kind, qubits, p, letters, tuple(faults), where))

    def flips(n: int) -> None:
        ins = circ.instructions[n]
        if not ins.args or ins.name not in ('M', 'MX', 'MPP'):
            return
        if ins.name == 'MPP':
            raise NotImplementedError("circuit_noise: a noisy MPP")
        for q in map(int, ins.targets):
            _k, after = around(q, n + 1)
            if not is_reset(after) and (after is not None or q in outputs):
                raise NotImplementedError("circuit_noise: qubit {} is used after its noisy measurement "
                                          "without a reset".format(q))
            # X right before the measurement: after the Hadamard of an MX, else after the operation before
            mine = [k for k in timeline[q] if ops[k][0] == n and ops[k][3][q] is not None]
            if not mine:
                mine = [k for k in timeline[q] if ops[k][0] < n][-1:]
            spot = ops[mine[-1]][3][q] if mine else None
            if spot is None:
                raise NotImplementedError("circuit_noise: qubit {} has no operation before its noisy "
                                          "measurement".format(q))
            add(ins.name, 'measurement', (q,), ins.args[0], ('flip',), [{spot: 'X'}], '{} {}'.format(ins.name, q))

    lines = sorted(circ.noise, key=lambda item: item[0])           # (instructions before it, noise line)
    done, start = 0, 0
    for (n, noise), following in itertools.zip_longest(lines, lines[1:]):
        while done < n:
            flips(done)
            done += 1
        acted = {q for ins in circ.instructions[start:n] if not _fed(ins) and ins.name not in ('M', 'MX', 'MPP')
                 for q in map(int, ins.targets)}                    # acted on in this time step
        p = noise.args[0]
        targets = [int(t) for t in noise.targets]
        if noise.name == 'DEPOLARIZE2':
            for c, t in zip(targets[::2], targets[1::2]):
                kc, kt = around(c, n)[0], around(t, n)[0]
                if kc is None or kc != kt:
                    raise NotImplementedError("circuit_noise: DEPOLARIZE2 {} {} does not follow a gate on these "
                                              "qubits".format(c, t))
                a, b = ops[kc][3][c], ops[kc][3][t]
                assert a is not None and b is not None
                pairs = [(x, y) for x in 'IXYZ' for y in 'IXYZ' if x + y != 'II']
                add('DEPOLARIZE2', 'gate', (c, t), p, tuple(x + y for x, y in pairs),
                    [{pl: w for pl, w in ((a, x), (b, y)) if w != 'I'} for x, y in pairs], words(kc))
        elif noise.name in _LETTERS:
            for q in targets:
                last = around(q, n)[0]
                kind = 'idle' if q not in acted else 'reset' if is_reset(last) else 'gate'
                spot, letters = pauli(q, n), tuple(_LETTERS[noise.name])
                add(noise.name, kind, (q,), p, letters, [] if spot is None else [{spot: w} for w in letters],
                    words(last))
        else:
            raise NotImplementedError("circuit_noise: the noise line {}".format(noise.name))
        if following is None or following[0] != n:
            start = n
    while done < len(circ.instructions):
        flips(done)
        done += 1
    return CircuitNoise(formulas, out)


def program_noise(program: Any, p: float, first: int = 0, last: int | None = None, *, preparations: bool = True,
                  final_check: bool = True, code_out: Any = None) -> CircuitNoise:
    """Circuit-level noise of strength ``p`` on stages ``first`` .. ``last`` of ``program``, without a circuit file.

    The noise sits on the time steps that :func:`~zxqec.qprogram.circuit_distance` uses: gates
    with the same ``layer`` run together, every other gate in a step of its own (``SWAP`` and
    gates with a duration take more). The rules are its ``'full'`` noise too:

    ========================  =================================================================
    after a two-qubit gate    one of the 15 two-qubit Paulis, ``p/15`` each
    after a one-qubit gate    ``X``, ``Y`` or ``Z``, ``p/3`` each; also after ``T`` and after a fed-forward Pauli
    on a waiting qubit        ``X``, ``Y`` or ``Z``, ``p/3`` each, in every step it waits
    after a reset             ``X``
    before a measurement      ``X``: the result is flipped, and so is the qubit if it is used again
    at a preparation          ``X`` for ``|0>``, ``Z`` for ``|+>``
    ========================  =================================================================

    A qubit waits when it holds a state and no gate acts on it: from the start (or from its
    preparation, for a program that prepares qubits when first used) until it is measured, and
    again after a reset. :func:`~zxqec.qprogram.circuit_distance` prepares qubits without errors,
    never has a ``T`` and stops at ``last``, where this function runs the later stages without
    errors. With ``preparations=False`` and ``last`` the program's last stage, the two put the same
    errors on a program without ``T``, so they give the same fault distance.

    Each error is put on a place of :func:`~zxqec.qprogram.error_formulas` (called here with
    ``starts=True``, ``final_check`` and ``code_out``): an error on a waiting qubit acts like the
    same error right after the gate before it, or at its start place before its first gate. An
    error on a qubit that is reset next, or that no gate uses again and is not an output, does
    nothing (``faults == ()``). The stages outside ``first`` .. ``last`` are perfect. Programs that
    :func:`~zxqec.qprogram.error_formulas` refuses (for example with a post-selection) are refused.
    """
    from pyzx.spacetime import used_qubits

    from .distance import _live_at_cut, _schedule
    from .faults import _qubits_of, error_formulas

    last = program.num_stages - 1 if last is None else last
    if not 0 <= first <= last < program.num_stages:
        raise ValueError("program_noise: the program has stages 0 to {}, not {} to {}".format(
            program.num_stages - 1, first, last))
    formulas = error_formulas(program, final_check, code_out, stages=range(first, last + 1), starts=True)
    place = {(pl.stage, pl.gate, pl.qubit): pl.index for pl in formulas.places if pl.name != 'start'}
    outputs = set(formulas.frame)
    later: dict[int, list[Any]] = defaultdict(list)         # qubit -> the gates on it from stage first on, in order
    for st in program.stages[first:]:
        if st.kind == 'circuit':
            for g in st.circuit.gates:
                for q in _qubits_of(g):
                    later[q].append(g)
    done: dict[int, int] = defaultdict(int)                 # qubit -> how many of them have ended
    spot: dict[int, int | None] = {pl.qubit: pl.index for pl in formulas.places if pl.name == 'start'}
    out: list[NoiseLocation] = []

    def acts(q: int) -> bool:
        """Whether a Pauli on ``q`` now can do something: a gate other than a reset uses it next, or it is an output."""
        rest = later[q][done[q]:]
        return type(rest[0]).__name__ != 'Reset' if rest else q in outputs

    def add(channel: str, kind: str, qubits: tuple[int, ...], letters: tuple[str, ...],
            faults: list[dict[int, str]], where: str) -> None:
        out.append(NoiseLocation(len(out), channel, kind, qubits, p, letters, tuple(faults), where))

    def one(channel: str, kind: str, q: int, letters: str, where: str) -> None:
        at = spot[q]
        if at is None:
            raise NotImplementedError("program_noise: an error on qubit {} {}, after its measurement and before "
                                      "its next gate".format(q, where))
        add(channel, kind, (q,), tuple(letters), [{at: w} for w in letters] if acts(q) else [], where)

    if preparations:
        for q, state in sorted(program._initial_states.items()):
            use = program._first_use(q) if program._prepare_when_used else 0
            if use is not None and first <= use <= last:
                one('X_ERROR' if state == '0' else 'Z_ERROR', 'reset', q, 'X' if state == '0' else 'Z',
                    'preparation of qubit {} in |{}>'.format(q, state))
    program.graph()                                          # the ticks of permutation stages
    live = _live_at_cut(program, first)
    for s in range(first, last + 1):
        stage = program.stages[s]
        if stage.kind == 'permutation':
            ticks = 0 if stage.ticks is None else stage.ticks[1] - stage.ticks[0] + 1
            for _ in range(ticks):
                for q in sorted(live):
                    one('DEPOLARIZE1', 'idle', q, 'XYZ', 'waiting during permutation stage {}'.format(s))
            continue
        for q in range(program.qubits):
            if program._prepare_when_used and q in program._initial_states and program._first_use(q) == s:
                live.add(q)
        scheduled, length = _schedule(program, list(stage.circuit.gates))
        for tick in range(length):
            active = {q for _j, a, b, g in scheduled if a <= tick < b for q in used_qubits(g)}
            busy: set[int] = set()
            for j, _a, b, g in scheduled:
                if b - 1 != tick:
                    continue
                name, qs = type(g).__name__, _qubits_of(g)
                busy |= set(qs)
                if name == 'Measurement':
                    q = g.target
                    if spot[q] is None:
                        raise NotImplementedError("program_noise: qubit {} is measured twice with no gate in "
                                                  "between".format(q))
                    add('M', 'measurement', (q,), ('flip',), [{spot[q]: 'X'}], 'stage {}: {}'.format(s, g))
                    live.discard(q)
                    spot[q] = None
                    done[q] += 1
                    continue
                for q in qs:
                    spot[q] = place[s, j, q]
                    done[q] += 1
                where = 'stage {}: {}'.format(s, g)
                if len(qs) == 2:
                    pairs = [(x, y) for x in 'IXYZ' for y in 'IXYZ' if x + y != 'II']
                    a, b2 = (place[s, j, q] for q in qs)
                    add('DEPOLARIZE2', 'gate', tuple(qs), tuple(x + y for x, y in pairs),
                        [{pl: w for pl, w in ((a, x), (b2, y)) if w != 'I'} for x, y in pairs], where)
                elif len(qs) == 1 and name == 'Reset':
                    live.add(qs[0])
                    one('X_ERROR', 'reset', qs[0], 'X', where)
                elif len(qs) == 1:
                    one('DEPOLARIZE1', 'gate', qs[0], 'XYZ', where)
                else:
                    raise NotImplementedError("program_noise: no noise rule for {}".format(g))
            for q in sorted(live - active - busy):
                one('DEPOLARIZE1', 'idle', q, 'XYZ', 'stage {}, step {}: waiting'.format(s, tick))
    return CircuitNoise(formulas, out)


def _is_measurement(g: Any) -> bool:
    return type(g).__name__ == 'Measurement'


def uniform_noise(text: str, p: float) -> str:
    """``text``, a circuit in Stim's format without noise, with uniform circuit noise of strength ``p``.

    The rules are those of the published cultivation circuits (see the module docstring),
    applied to each time step, the operations between two ``TICK`` lines: each operation gets
    its error, and every other qubit of the circuit waits and gets ``DEPOLARIZE1``. A measured
    qubit also gets ``DEPOLARIZE1`` after its measurement, as in the published files. Paulis
    fed forward from results take no time and get no noise. Applied to Gidney, Shutty and
    Jones's d = 5 circuit with its noise removed, this gives their noise back (a test).
    """
    circ = parse_stim(text)
    if circ.noise or any(ins.args for ins in circ.instructions):
        raise ValueError("uniform_noise: the circuit has noise already")
    out: list[str] = []
    step: list[tuple[str, list[str]]] = []
    everyone = sorted(circ.coords) or sorted({int(t) for ins in circ.instructions for t in ins.targets
                                              if t.isdigit()})
    after = {'R': 'X_ERROR', 'RX': 'Z_ERROR', 'CX': 'DEPOLARIZE2', 'CNOT': 'DEPOLARIZE2', 'CZ': 'DEPOLARIZE2'}

    def close() -> None:
        if not step:
            return
        lines: dict[str, list[str]] = defaultdict(list)
        busy: set[int] = set()
        for name, targets in step:
            busy |= {int(t) for t in targets}
            lines[after.get(name, 'DEPOLARIZE1')] += targets
        for channel in ('X_ERROR', 'Z_ERROR', 'DEPOLARIZE2', 'DEPOLARIZE1'):
            targets = lines[channel] + ([str(q) for q in everyone if q not in busy] if channel == 'DEPOLARIZE1' else [])
            if targets:
                out.append('{}({:g}) {}'.format(channel, p, ' '.join(targets)))
        step.clear()

    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        name = line.split('(', 1)[0].split()[0] if line else ''
        if name == 'TICK':
            close()
        elif name == 'MPP':
            raise NotImplementedError("uniform_noise: MPP")
        elif name and name not in ('QUBIT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE', 'SHIFT_COORDS'):
            targets = line.split()[1:]
            if not any(t.startswith('rec[') for t in targets):
                step.append((name, targets))
                if name in ('M', 'MX'):
                    raw = '{}({:g}) {}'.format(name, p, ' '.join(targets))
        out.append(raw)
    close()
    return '\n'.join(out) + '\n'
