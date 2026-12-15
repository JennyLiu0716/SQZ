"""The supports of a Clifford map (the paper's Proposition 3.1) and the stabilizers that survive phase effects
(Corollary E.3), each checked against the matrix of the map."""
import itertools
import random
from fractions import Fraction

import numpy as np
import pytest
from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, CZ, HAD, S, T
from pyzx.graph import Graph
from pyzx.symbolic import new_var
from pyzx.utils import VertexType

from zxqec.codes import (CliffordSupports, NotACodeError, NotCliffordError, OutcomeDependentCodeError,
                         clifford_plus_phases, clifford_supports)
from zxqec.gpf import boolean_variables

MATS = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}


def _value(s, run):
    """A sign (0, 1 or a Boolean polynomial) in one run (a dict from outcome names to 0/1)."""
    if isinstance(s, (int, np.integer)):
        return int(s) % 2
    subs = {v: Fraction(run[getattr(v, "name", str(v))]) for v in s.free_vars()}
    c = s.substitute(subs) if subs else s
    total = sum((Fraction(cc) for cc, t in c.terms if not t.vars), Fraction(0)) if hasattr(c, 'terms') else c
    return int(total) % 2


def _pauli(p, run):
    m = np.array([[1]])
    for c in p.letters:
        m = np.kron(m, MATS[c])
    return (-1) ** _value(p.sign, run) * m


def _projector(paulis, n, run):
    """The projector onto the common +1 eigenspace of ``paulis`` on ``n`` qubits."""
    m = np.eye(2 ** n, dtype=complex)
    for p in paulis:
        m = m @ (np.eye(2 ** n) + _pauli(p, run)) / 2
    return m


def _runs(g):
    names = boolean_variables(g)
    return [dict(zip(names, bits)) for bits in itertools.product((0, 1), repeat=len(names))]


def _matrix(g, run, k_in, k_out):
    h = g.substitute_variables({v: Fraction(b) for v, b in run.items()}) if run else g.copy()
    return np.asarray(h.to_matrix(preserve_scalar=True)).reshape(2 ** k_out, 2 ** k_in)


def _check_against_matrix(g, sup):
    """Prop. 3.1 in every run: D D^dag = c Pi_out and D^dag D = c Pi_in with one c > 0, or D = 0 exactly when
    a detector is 1 (or in every run, for the zero map)."""
    k_in, k_out = sup.k_in, sup.k_out
    for run in _runs(g):
        d = _matrix(g, run, k_in, k_out)
        if sup.zero or any(_value(t, run) for t in sup.detectors):
            assert np.allclose(d, 0, atol=1e-9)
            continue
        assert not np.allclose(d, 0, atol=1e-9)
        p_out, p_in = _projector(sup.output_stabilizers, k_out, run), _projector(sup.input_stabilizers, k_in, run)
        c = np.trace(d.conj().T @ d).real / 2 ** sup.k
        assert c > 1e-9
        assert np.allclose(d @ d.conj().T, c * p_out, atol=1e-8)
        assert np.allclose(d.conj().T @ d, c * p_in, atol=1e-8)
        assert np.linalg.matrix_rank(d, tol=1e-8) == 2 ** sup.k


def _random_map(rng, symbolic):
    """A random Clifford map: a circuit with some inputs and outputs plugged by Z or X states and effects
    (post-selections), with outcome bits on a few spiders when ``symbolic``."""
    n = rng.randint(1, 4)
    c = Circuit(n)
    for _ in range(rng.randint(1, 4 * n)):
        r = rng.random()
        if r < .35 or n == 1:
            q = rng.randrange(n)
            c.add_gate(HAD(q) if rng.random() < .5 else S(q))
        else:
            a, b = rng.sample(range(n), 2)
            c.add_gate(CNOT(a, b) if r < .7 else CZ(a, b))
    g = c.to_graph()
    ins, outs = list(g.inputs()), list(g.outputs())
    keep_in = [b for b in ins if rng.random() < .7]
    keep_out = [b for b in outs if rng.random() < .7]
    for b in ins + outs:
        if b not in keep_in and b not in keep_out:
            g.set_type(b, VertexType.Z if rng.random() < .5 else VertexType.X)
            g.set_phase(b, Fraction(rng.choice([0, 1])))
    g.set_inputs(tuple(keep_in))
    g.set_outputs(tuple(keep_out))
    if symbolic:
        spiders = [v for v in g.vertices() if g.type(v) in (VertexType.Z, VertexType.X)]
        for j in range(rng.randint(1, 3)):
            if spiders:
                v = rng.choice(spiders)
                g.set_phase(v, g.phase(v) + new_var('c[{}]'.format(j), True, g.var_registry))
    return g


@pytest.mark.parametrize('symbolic', [False, True])
def test_supports_match_the_matrix_on_random_maps(symbolic):
    # isometries, projectors, states, effects, post-selections, with outcome bits on some spiders: in every run
    rng = random.Random(3 if symbolic else 4)
    checked, zero, with_detectors = 0, 0, 0
    for _ in range(150):
        g = _random_map(rng, symbolic)
        try:
            sup = clifford_supports(g)
        except OutcomeDependentCodeError:
            continue                               # the stabilizers themselves change with the run
        _check_against_matrix(g, sup)
        checked += 1
        zero += sup.zero
        with_detectors += bool(sup.detectors)
    assert checked > 120 and zero > 0
    assert with_detectors > 0 or not symbolic


def _zz_projector(sign=0):
    """Measure Z0 Z1 and keep the result ``sign`` (a bit, or an outcome)."""
    g = Graph()
    i0, i1 = g.add_vertex(VertexType.BOUNDARY, 0, 0), g.add_vertex(VertexType.BOUNDARY, 1, 0)
    a, b = g.add_vertex(VertexType.Z, 0, 1), g.add_vertex(VertexType.Z, 1, 1)
    m = g.add_vertex(VertexType.X, 2, 1)
    o0, o1 = g.add_vertex(VertexType.BOUNDARY, 0, 2), g.add_vertex(VertexType.BOUNDARY, 1, 2)
    for e in [(i0, a), (a, o0), (i1, b), (b, o1), (a, m), (b, m)]:
        g.add_edge(e)
    g.set_phase(m, new_var(sign, True, g.var_registry) if isinstance(sign, str) else Fraction(sign))
    g.set_inputs((i0, i1))
    g.set_outputs((o0, o1))
    return g


def _texts(paulis):
    return [str(p) for p in paulis]


def test_supports_of_the_zz_projector_with_a_fixed_and_a_measured_result():
    sup = clifford_supports(_zz_projector())
    assert isinstance(sup, CliffordSupports) and sup.k == 1 and not sup.zero
    assert _texts(sup.input_stabilizers) == ['+ZZ'] and _texts(sup.output_stabilizers) == ['+ZZ']
    g = _zz_projector('m')
    sup = clifford_supports(g)
    assert _texts(sup.input_stabilizers) == ['(-1)^(m)ZZ'] and _texts(sup.output_stabilizers) == ['(-1)^(m)ZZ']
    _check_against_matrix(g, sup)


def test_a_unitary_around_a_projector_gives_a_projector_onto_the_turned_code():
    # Hadamards before and after the Z0 Z1 projector: the projector onto X0 X1 = +1
    c = Circuit(2)
    c.add_gate(HAD(0))
    c.add_gate(HAD(1))
    g = c.to_graph()
    g.compose(_zz_projector())
    g.compose(c.to_graph())
    sup = clifford_supports(g)
    assert _texts(sup.input_stabilizers) == ['+XX'] and _texts(sup.output_stabilizers) == ['+XX']
    _check_against_matrix(g, sup)


def test_a_cnot_after_the_projector_decodes_the_code():
    # Corollary E.1: the code Z0 Z1 pushed through CNOT 0 -> 1 is Z1 (qubit 1 is |0>)
    g = _zz_projector()
    c = Circuit(2)
    c.add_gate(CNOT(0, 1))
    g.compose(c.to_graph())
    sup = clifford_supports(g)
    assert _texts(sup.input_stabilizers) == ['+ZZ'] and _texts(sup.output_stabilizers) == ['+IZ']
    _check_against_matrix(g, sup)


def test_the_encoder_keeps_every_input_and_gives_out_its_code():
    c = Circuit(3)
    c.add_gate(CNOT(0, 1))
    c.add_gate(CNOT(0, 2))
    for q in range(3):
        c.add_gate(HAD(q))
    g = c.to_graph()
    g.apply_state('/00')
    sup = clifford_supports(g)
    assert sup.k == 1 and sup.input_stabilizers == []
    assert _texts(sup.output_stabilizers) == ['+XIX', '+IXX']        # the checks X0 X1, X1 X2 of the paper
    _check_against_matrix(g, sup)


def test_a_y_on_the_input_side_is_transposed():
    # the projector onto the +1 eigenstate of Y: the Choi state has -Y on its input; the input support is +Y
    st, ef = Circuit(1), Circuit(1)
    st.add_gate(HAD(0))
    st.add_gate(S(0))
    ef.add_gate(S(0, adjoint=True))
    ef.add_gate(HAD(0))
    s, e = st.to_graph(), ef.to_graph()
    s.apply_state('0')
    e.apply_effect('0')
    g = e.tensor(s)                                # <y+| on the input, |y+> on the output
    sup = clifford_supports(g)
    assert _texts(sup.input_stabilizers) == ['+Y'] and _texts(sup.output_stabilizers) == ['+Y'] and sup.k == 0
    _check_against_matrix(g, sup)


def test_the_zero_map_and_a_detector():
    z = Circuit(1).to_graph()
    z.apply_state('0')
    z.apply_effect('1')
    assert clifford_supports(z).zero
    d = Circuit(1).to_graph()
    d.apply_state('0')
    out = list(d.outputs())[0]
    d.set_type(out, VertexType.X)                  # measure Z, result r: zero unless r = 0
    d.set_phase(out, new_var('r', True, d.var_registry))
    d.set_outputs(())
    sup = clifford_supports(d)
    assert not sup.zero and [str(t) for t in sup.detectors] == ['r']
    _check_against_matrix(d, sup)


def test_a_non_clifford_map_is_refused():
    c = Circuit(1)
    c.add_gate(T(0))
    with pytest.raises(NotCliffordError):
        clifford_supports(c.to_graph())


def _ghz_with_phase_effect(angle):
    # the paper's example: the last qubit of a four-qubit GHZ state contracted with <0| + e^(i angle)<1|
    c = Circuit(4)
    c.add_gate(HAD(0))
    for q in (1, 2, 3):
        c.add_gate(CNOT(0, q))
    g = c.to_graph()
    g.apply_state('0000')
    last = list(g.outputs())[3]
    g.set_type(last, VertexType.Z)
    g.set_phase(last, angle)
    g.set_outputs(tuple(list(g.outputs())[:3]))
    return g


def _check_survivors(g, survivors):
    """Each surviving stabilizer P satisfies P F = F; returns whether F is non-zero (else the check says nothing)."""
    f = np.asarray(g.to_matrix(preserve_scalar=True)).reshape(2 ** len(g.outputs()), 2 ** len(g.inputs()))
    for p in survivors:
        assert np.allclose(_pauli(p, {}) @ f, f, atol=1e-8)
    return not np.allclose(f, 0, atol=1e-9)


def test_stabilizers_that_survive_a_phase_effect_on_ghz():
    g = _ghz_with_phase_effect(Fraction(1, 4))
    cp = clifford_plus_phases(g)
    assert cp.phases
    survivors = cp.surviving_stabilizers()
    assert np.allclose(_projector(survivors, 3, {}), _projector(_texts_to_paulis(['+ZZI', '+IZZ']), 3, {}))
    _check_survivors(g, survivors)


def _texts_to_paulis(texts):
    from zxqec.codes import PauliString
    return [PauliString.from_str(t) for t in texts]


def test_surviving_stabilizers_hold_on_random_clifford_plus_t_maps():
    rng = random.Random(5)
    nontrivial, nontrivial_in, zero_part = 0, 0, 0
    for _ in range(80):
        n = rng.randint(2, 4)
        c = Circuit(n)
        for _ in range(rng.randint(2, 4 * n)):
            r = rng.random()
            q = rng.randrange(n)
            a, b = rng.sample(range(n), 2)
            c.add_gate(T(q) if r < .2 else HAD(q) if r < .4 else S(q) if r < .5 else CNOT(a, b) if r < .8
                       else CZ(a, b))
        g = c.to_graph()
        ins, outs = list(g.inputs()), list(g.outputs())
        keep_in = [b for b in ins if rng.random() < .6]
        keep_out = [b for b in outs if rng.random() < .7]
        for b in ins + outs:
            if b not in keep_in and b not in keep_out:
                g.set_type(b, VertexType.Z if rng.random() < .5 else VertexType.X)
                g.set_phase(b, Fraction(rng.choice([0, 1])))
        g.set_inputs(tuple(keep_in))
        g.set_outputs(tuple(keep_out))
        cp = clifford_plus_phases(g)
        try:
            survivors = cp.surviving_stabilizers()
        except NotACodeError:                      # the Clifford part is zero, so the map is zero
            assert np.allclose(np.asarray(g.to_matrix(preserve_scalar=True)), 0, atol=1e-9)
            zero_part += 1
            continue
        nonzero = _check_survivors(g, survivors)
        nontrivial += nonzero and bool(survivors) and bool(cp.phases)
        kept = cp.surviving_input_stabilizers()      # F P = F for each: the inputs F keeps lie inside U's
        f = np.asarray(g.to_matrix(preserve_scalar=True)).reshape(2 ** len(g.outputs()), 2 ** len(g.inputs()))
        for q in kept:
            assert np.allclose(f @ _pauli(q, {}), f, atol=1e-8)
        nontrivial_in += nonzero and bool(kept) and bool(cp.phases)
    assert nontrivial > 15 and nontrivial_in > 5 and zero_part < 20


def test_the_z_checks_of_the_15_qubit_code_survive_transversal_t():
    # transversal T keeps the code of the [[15,1,3]] quantum Reed-Muller code, but Corollary E.3 proves only its
    # 10 Z checks: the 4 X checks touch the wires of the phase effects. A containing code, as the paper says.
    from pyzx.css import generate_css_encoder_graph
    from pyzx.linalg import Mat2
    sx = Mat2([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
               [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    enc, _ = generate_css_encoder_graph(sx, Mat2([[1] * 15]), 'Z-X')
    enc.auto_detect_io()
    tt = Circuit(15)
    for q in range(15):
        tt.add_gate(T(q))
    g = enc.copy()
    g.compose(tt.to_graph())
    cp = clifford_plus_phases(g)
    assert cp.phases
    survivors = cp.surviving_stabilizers()
    code = clifford_supports(enc).output_stabilizers
    assert len(code) == 14 and len(survivors) == 10
    assert all(not any(p.x) for p in survivors)                       # Z checks only
    z_checks = [p for p in code if not any(p.x)]
    assert _texts(survivors) == _texts(z_checks)     # both in echelon form: the same group (Z commutes with T)
