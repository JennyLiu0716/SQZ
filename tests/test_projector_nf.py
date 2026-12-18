"""The normal form of a Clifford projector, checked against matrices and against other ways to measure the same code."""
import itertools
import random
from fractions import Fraction

import numpy as np
import pytest
from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, CZ, HAD, NOT, S, T, Measurement
from pyzx.graph import Graph
from pyzx.utils import EdgeType, VertexType

from zxqec.codes import NotAProjectorError, NotCliffordError, code_of, logical_action, projector_normal_form
from zxqec.codes.gf2 import rank
from zxqec.gpf import boolean_variables, reduce_gpf
from zxqec.qprogram import QProgram

MATS = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}
FIVE = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
STEANE = ['XIXIXIX', 'IXXIIXX', 'IIIXXXX', 'ZIZIZIZ', 'IZZIIZZ', 'IIIZZZZ']


def _measure(ops, names=None, before=(), after=(), n=None):
    """The diagram of measuring the Paulis ``ops`` one after another, each with its own helper (result c[names[k]])."""
    n, m = n or len(ops[0]), len(ops)
    p = QProgram(n + m, bits=max(m, 1), initial_states={n + k: '+' for k in range(m)}, prepare_when_used=True)
    c = Circuit(n + m, bit_amount=max(m, 1))
    gates = list(before)
    for k, op in enumerate(ops):
        for q, a in enumerate(op):
            if a == 'Z':
                gates.append(CZ(n + k, q))
            elif a == 'X':
                gates.append(CNOT(n + k, q))
            elif a == 'Y':
                gates += [S(q, adjoint=True), CNOT(n + k, q), S(q)]
        gates += [HAD(n + k), Measurement(n + k, names[k] if names else k)]
    for gate in gates + list(after) or [HAD(0), HAD(0)]:       # nothing to do: the identity
        c.add_gate(gate)
    p.add_circuit(c, name='block')
    return p.block_graph(0, 0, classical=False)


def _pauli(letters, sign=0):
    out = np.eye(1)
    for a in letters:
        out = np.kron(out, MATS[a])
    return (-1) ** sign * out


def _random_group(rng, n, m):
    """``m`` independent commuting Paulis on ``n`` qubits, as strings of letters."""
    ops = []
    while len(ops) < m:
        new = ''.join(rng.choice('IXYZ') for _ in range(n))
        if all(sum(a != b and 'I' not in (a, b) for a, b in zip(new, op)) % 2 == 0 for op in ops):
            rows = [[a in 'XY' for a in op] + [a in 'YZ' for a in op] for op in ops + [new]]
            if rank(np.array(rows, np.uint8)) == len(rows):
                ops.append(new)
    return ops


def _product(ops):
    """The product of commuting strings: its letters and its sign."""
    mat = np.linalg.multi_dot([np.eye(2 ** len(ops[0]))] + [_pauli(op) for op in ops] + [np.eye(2 ** len(ops[0]))])
    letters = ''
    for column in zip(*ops):
        x, z = (sum(a in which for a in column) % 2 for which in ('XY', 'YZ'))
        letters += 'IXZY'[x + 2 * z]
    return letters, 0 if np.allclose(mat, _pauli(letters)) else 1


def _same_map(a, b):
    """Equal up to a non-zero scalar."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return na > 1e-9 and nb > 1e-9 and abs(abs(np.vdot(a, b)) - na * nb) < 1e-7 * na * nb


def _in_run(g, run):
    """The matrix of ``g`` with the outcomes of ``run`` (a dict from names to 0/1)."""
    h = g.copy()
    for v in h.vertices():
        ph = h.phase(v)
        if hasattr(ph, 'free_vars'):
            values = {x: Fraction(run[x.name]) for x in ph.free_vars()}
            ph = ph.substitute(values) if values else ph
            h.set_phase(v, sum((Fraction(c) for c, t in ph.terms if not t.vars), Fraction(0)) % 2
                        if hasattr(ph, 'terms') else Fraction(ph) % 2)
    return h.to_matrix(preserve_scalar=True)


def test_it_is_the_projector_by_matrix():
    rng = random.Random(1)
    for n in range(1, 5):
        for m in range(n + 1):
            for _ in range(5):
                ops = _random_group(rng, n, m)
                signs = [rng.randrange(2) for _ in ops]
                pi = np.eye(2 ** n, dtype=complex)
                for op, s in zip(ops, signs):
                    pi = pi @ (np.eye(2 ** n) + _pauli(op, s)) / 2
                # from the diagram of the projector: the measurement with its results replaced by the signs
                g = _measure(ops, n=n)
                for v in g.vertices():
                    ph = g.phase(v)
                    if hasattr(ph, 'free_vars') and ph.free_vars():
                        (x,) = ph.free_vars()
                        g.set_phase(v, signs[int(x.name[2:-1])])
                nf = projector_normal_form(g)
                assert _same_map(nf.to_graph().to_matrix(preserve_scalar=True), pi)
                assert (len(nf.x_rows) + len(nf.z_rows), nf.n) == (m, n)
                # and the stabilizers it gives back have the sign +1 on the projector
                for s in nf.stabilizers():
                    assert np.allclose(_pauli(s.letters, int(s.sign) % 2) @ pi, pi)


@pytest.mark.parametrize('ops', [FIVE, ['XZI', 'ZYX'], ['YYI', 'IYY'], ['ZZI', 'IZZ', 'XXX']])
def test_every_run_of_a_measurement(ops):
    g = _measure(ops)
    nf = projector_normal_form(g).to_graph()
    names = sorted(boolean_variables(g))
    assert len(names) == len(ops)
    for bits in itertools.product((0, 1), repeat=len(names)):
        run = dict(zip(names, bits))
        assert _same_map(_in_run(g, run), _in_run(nf, run))


def test_other_ways_to_measure_the_same_code_give_the_same_form():
    rng = random.Random(2)
    changed = 0
    for n in (3, 4, 5):
        for _ in range(8):
            m = rng.randrange(2, n + 1)
            ops = _random_group(rng, n, m)
            while True:                                        # other generators: sums of the rows, in another order
                t = [[rng.randrange(2) for _ in range(m)] for _ in range(m)]
                if rank(np.array(t, np.uint8)) == m:
                    break
            other = [_product([ops[i] for i in range(m) if row[i]]) for row in t]
            a, b = _measure(ops), _measure([letters for letters, _ in other])
            run = {'c[%d]' % i: rng.randrange(2) for i in range(m)}
            for g, values in ((a, run), (b, {'c[%d]' % k: (sum(run['c[%d]' % i] for i in range(m) if row[i]) + s) % 2
                                             for k, (row, (_, s)) in enumerate(zip(t, other))})):
                for v in g.vertices():
                    ph = g.phase(v)
                    if hasattr(ph, 'free_vars') and ph.free_vars():
                        (x,) = ph.free_vars()
                        g.set_phase(v, values[x.name])
            assert projector_normal_form(a) == projector_normal_form(b)
            changed += reduce_gpf(a.clone()).to_graph().num_edges() != reduce_gpf(b.clone()).to_graph().num_edges()
    assert changed                                             # the reduction alone does not give one form


def test_the_five_qubit_code_and_css_codes():
    nf = projector_normal_form(_measure(FIVE))
    assert nf.s_gates == () and nf.cz_gates == ((0, 1), (0, 4), (1, 2), (2, 3), (3, 4))        # a ring of CZ gates
    assert len(nf.x_rows) == 4 and not len(nf.z_rows)
    css = projector_normal_form(_measure(STEANE))
    assert css.is_css and (len(css.x_rows), len(css.z_rows)) == (3, 3)
    turned = projector_normal_form(_measure([''.join('Y' if a == 'X' and q < 2 else a for q, a in enumerate(op))
                                             for op in STEANE]))
    s = [S(q) for q in (0, 1)]
    s_dag = [S(q, adjoint=True) for q in (0, 1)]
    assert not turned.is_css and turned == projector_normal_form(_measure(STEANE, before=s_dag, after=s))
    # no checks: bare wires
    empty = projector_normal_form(_measure([], n=3)).to_graph()
    assert empty.num_vertices() == 6 and empty.num_edges() == 3
    # H on every qubit, the checks, H on every qubit: again a projector, with X and Z swapped
    h = [HAD(q) for q in range(7)]
    assert projector_normal_form(_measure(STEANE, before=h, after=h)).is_css


def test_from_a_code():
    code = code_of(_encoder_of_five())
    nf = projector_normal_form(code)
    assert code.parameters == (5, 1, 3) and not nf.is_css and nf.qubits == tuple(code.qubits)
    assert projector_normal_form(nf.to_graph()) == nf          # the normal form of a normal form is itself
    e = code.encoder().to_matrix()                             # E^dag ; E is the same projector, for this encoder and
    f = _encoder_of_five().to_matrix()                         # for another one
    for m in (e, f):
        assert _same_map(nf.to_graph().to_matrix(preserve_scalar=True), m @ m.conj().T)


def _encoder_of_five():
    """An encoder of a [[5,1,3]] code: the input copied in the X basis onto five qubits, and a ring of CZ gates."""
    g = Graph()
    i = g.add_vertex(VertexType.BOUNDARY, 2, 0)
    x = g.add_vertex(VertexType.Z, 2, 1)
    zs = [g.add_vertex(VertexType.Z, q, 2) for q in range(5)]
    outs = [g.add_vertex(VertexType.BOUNDARY, q, 3) for q in range(5)]
    g.add_edge((i, x))
    for q in range(5):
        g.add_edge((x, zs[q]), EdgeType.HADAMARD)
        g.add_edge((zs[q], zs[(q + 1) % 5]), EdgeType.HADAMARD)
        g.add_edge((zs[q], outs[q]))
    g.set_inputs((i,))
    g.set_outputs(tuple(outs))
    return g


def test_maps_that_are_not_projectors_are_refused():
    every = range(7)
    for g in (_measure([], n=2, before=[HAD(0)]), _measure([], n=2, before=[CNOT(0, 1)]),
              _measure(STEANE, after=[NOT(q) for q in every]),         # a logical X: the same checks in and out
              _measure(STEANE, after=[S(q) for q in every]),           # a logical S (or its adjoint)
              _measure(STEANE, after=[NOT(0)])):                       # the checks come out with other signs
        with pytest.raises(NotAProjectorError):
            projector_normal_form(g)
    with pytest.raises(NotAProjectorError):
        projector_normal_form(_encoder_of_five())
    with pytest.raises(NotCliffordError):
        projector_normal_form(_measure([], n=1, before=[T(0)]))
    with pytest.raises(TypeError):
        projector_normal_form('ZZ')


def test_signs_modulo_the_detectors():
    # two checks, each measured twice: c[0] = c[2] and c[1] = c[3]; the signs use the earliest results
    nf = projector_normal_form(_measure(['ZZI', 'IZZ', 'ZZI', 'IZZ']))
    other = projector_normal_form(_measure(['IZZ', 'ZZI', 'IZZ', 'ZZI'], names=[3, 2, 1, 0]))
    assert len(nf.detectors) == 2 and nf == other
    assert {str(x) for s in nf.z_signs for x in s.free_vars()} == {'c[0]', 'c[1]'}


def test_blocks_of_a_program():
    from .test_code_switching import FIX, GAUGE, _there_and_back
    p = _there_and_back()
    level = p.group_stages([(0, 0, 'Steane code'), (1, 1, 'cube state'), (2, 3, 'switch'), (4, 5, 'switch back')])
    for stage, rows, ops in ((2, 'z_rows', GAUGE), (4, 'x_rows', FIX)):
        nf = projector_normal_form(p.block_graph(0, stage, classical=False))
        wanted = np.zeros((3, 15), np.uint8)
        for k, op in enumerate(ops):
            wanted[k, op] = 1
        found = getattr(nf, rows)
        assert nf.is_css and len(found) == 3 and rank(np.concatenate([found, wanted])) == 3
        assert len(nf.detectors) == 3                                   # the flags
    for block in (2, 3):                                                # with its correction it is not a projector,
        with pytest.raises(NotAProjectorError, match='signs'):          # although the flags are detectors
            projector_normal_form(p.block_graph(level, block, classical=False))


def test_a_logical_measurement():
    from .test_code_switching import STEANE as ENCODER
    p = QProgram(15, bits=1, initial_states={k: '0' for k in range(15) if k not in (2, 9)}, prepare_when_used=True)
    encode = Circuit(15, bit_amount=1)
    for offset in (0, 7):
        for gate in ENCODER:
            encode.add_gate(HAD(gate.target + offset) if isinstance(gate, HAD)
                            else CNOT(gate.control + offset, gate.target + offset))
    p.add_circuit(encode, name='two Steane blocks')
    c = Circuit(15, bit_amount=1)
    for q in (0, 1, 2, 7, 8, 9):                                        # logical Z of each block
        c.add_gate(CNOT(q, 14))
    c.add_gate(Measurement(14, 0))
    p.add_circuit(c, name='measure logical ZZ')
    code = p.code_at(0)
    nf = projector_normal_form(logical_action(p.block_graph(0, 1, classical=False), code, code).graph)
    assert [(s.letters, str(s.sign)) for s in nf.stabilizers()] == [('ZZ', 'c[0]')]


def test_describe_and_draw():
    nf = projector_normal_form(_measure(FIVE))
    text = nf.describe()
    assert 'CZ 0-1, 0-4, 1-2, 2-3, 3-4' in text and 'Z checks  none' in text
    import matplotlib
    matplotlib.use('Agg')
    assert len(nf.draw().axes) == 1
    for ops in (FIVE, STEANE, ['XXX'], ['ZZI', 'IZZ', 'XXX'], ['X']):           # no check drawn on a wire or on another
        g = projector_normal_form(_measure(ops)).to_graph()
        places = [(g.row(v), g.qubit(v)) for v in g.vertices() if g.row(v) in (2.5, 6.5)]
        assert len(places) == len(set(places)) == len(ops) and all(q % 1 == 0.5 for _, q in places)


@pytest.mark.parametrize('ops', [FIVE, STEANE, ['ZZIII', 'IZZII', 'IIZZI', 'XXXXZ']])
def test_the_signs_are_drawn_clear_of_the_wires(ops):
    import matplotlib
    matplotlib.use('Agg')
    nf = projector_normal_form(_measure(ops))
    fig = nf.draw()
    fig.canvas.draw()
    ax = fig.axes[0]
    signs = [t for t in ax.texts if t.get_color() == 'blue']
    assert len(signs) == len(ops)
    assert sorted(t.get_text().replace('\n', ' ') for t in signs) == sorted(str(s) for s in nf.x_signs + nf.z_signs)
    d_dag, d = (ax.texts[i].get_position()[0] for i in (len(ops), -1))          # the names of the first and last layer
    for t in signs:
        box = t.get_window_extent().transformed(ax.transData.inverted())
        assert all(not box.y0 <= -q <= box.y1 for q in range(nf.n))             # no wire under it
        assert nf.is_css or (d_dag + 0.2 < box.x0 and box.x1 < d - 0.2)         # and it ends before D^dag and D
