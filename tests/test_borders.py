"""Do the blocks of a level fit together (QProgram.check_borders)? The verdicts on the fold-transversal Hadamard,
with and without its wiring error, on small programs, and the 'never' verdict checked against matrices."""
import os
import random
import sys
from fractions import Fraction

import numpy as np
import pytest
from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, CZ, HAD, NOT, S, Measurement, PostSelect
from pyzx.utils import VertexType

from zxqec.codes import PauliString, clifford_supports
from zxqec.qprogram import BlockSupports, QProgram
from zxqec.qprogram.borders import _compare

from .programs import steane_t_injection


def _fold_h(**kw):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'examples'))
    import interactive_fold_h_3d as fth
    return fth.build_program(prepare_when_used=True, post_select_encoder=True, cross_inside=True, **kw)


def test_every_border_of_the_fold_transversal_hadamard_fits():
    rep = _fold_h().check_borders(0)
    assert rep.ok
    assert [b.verdict for b in rep.borders] == ['inside'] * 6 + ['same']
    # the encoder is post-selected, so the first Z checks after H must read 0: four detectors at the border
    assert len(rep.borders[1].conditions) == 4
    assert all(b.arriving.exact and len(b.arriving.output_stabilizers) == 8 for b in rep.borders)   # [[9,1,3]]
    assert rep.blocks[1].unitary and rep.blocks[4].unitary                     # transversal H, the rotation


def test_the_wiring_error_is_a_hard_border_where_the_block_alone_still_fits():
    rep = _fold_h(miswired=True).check_borders(0)
    assert not rep.ok
    b = rep.borders[4]                                                          # rotate 90 | Z checks
    assert b.verdict == 'noncommuting' and b.hard and b.clashes
    # the rotation alone keeps and gives out every state, so without the code carried from before it fits
    assert b.alone == 'compatible'
    # the blocks alone find the error one border later: the Z checks after it clash with the X checks
    assert [x.alone for x in rep.borders[4:6]] == ['compatible', 'noncommuting']


def _program(stages, n=1, **kw):
    p = QProgram(n, bits=2, **kw)
    for name, gates in stages:
        c = Circuit(n, bit_amount=2)
        for g in gates:
            c.add_gate(g)
        p.add_circuit(c, name=name)
    return p


def test_a_post_selection_that_contradicts_the_state_never_fits():
    p = _program([('flip', [NOT(0)]), ('post-select 0', [PostSelect(0, '0')])], initial_states={0: '0'})
    b = p.check_borders(0).borders[0]
    assert b.verdict == 'never' and b.hard


def test_a_measurement_after_an_open_input_adds_a_check_and_after_a_state_gives_a_detector():
    p = _program([('H', [HAD(0)]), ('measure', [Measurement(0, 0)])])
    b = p.check_borders(0).borders[0]
    assert b.verdict == 'compatible' and b.soft and not b.conditions
    p = _program([('H', [HAD(0), HAD(0)]), ('measure', [Measurement(0, 0)])], initial_states={0: '0'})
    b = p.check_borders(0).borders[0]
    assert b.verdict == 'same' and [str(c) for c in b.conditions] == ['c[0]']


def test_the_t_injection_is_read_through_its_clifford_part():
    rep = steane_t_injection().check_borders(0)
    assert not rep.blocks[1].exact                                              # prepare T|+>
    assert [b.verdict for b in rep.borders] == ['inside'] * 4 + ['noncommuting', 'inside']   # the readout
    # the T gate is in the next block at border 0 and in the arriving prefix after it: containing codes, so a
    # soft verdict only means that no clash was found
    assert [b.exact for b in rep.borders] == [False] * 6
    assert rep.borders[0].arriving.exact and not rep.borders[0].keeps.exact
    assert len(rep.borders[2].conditions) == 6                                  # first checks of the magic block


def _vector(poly, names):
    v = np.zeros(len(names) + 1, np.uint8)
    for c, t in poly.terms:
        if not t.vars:
            v[-1] ^= int(c) % 2
            continue
        (var, power), = t.vars
        v[names.index(var.name)] ^= int(c) % 2
    return v


@pytest.mark.parametrize('miswired', [False, True])
def test_the_conditions_at_the_borders_are_the_detectors_of_the_program(miswired):
    from zxqec.codes.gf2 import rank
    from zxqec.gpf import reduce_gpf
    p = _fold_h(miswired=miswired)
    conditions = [c for b in p.check_borders(0).borders for c in b.conditions]
    detectors = reduce_gpf(p.prefix_graph(p.num_stages - 1).copy()).detectors
    names = sorted({v.name for q in conditions + list(detectors) for v in q.free_vars()})
    c = np.array([_vector(q, names) for q in conditions])
    d = np.array([_vector(q, names) for q in detectors])
    assert len(conditions) == len(detectors) == (22 if miswired else 24)
    assert rank(c) == rank(d) == rank(np.vstack([c, d])) == len(detectors)


def _supports(texts, qubits):
    return [PauliString.from_str(t) if isinstance(t, str) else t for t in texts], tuple(qubits)


def _side(out_texts, out_qubits, in_texts, in_qubits):
    a, oq = _supports(out_texts, out_qubits)
    b, iq = _supports(in_texts, in_qubits)
    left = BlockSupports('a', (), oq, [], a)
    right = BlockSupports('b', iq, (), b, [])
    return _compare(left, right)


@pytest.mark.parametrize('keeps, verdict', [
    (['+ZZI'], 'inside'), (['+ZZI', '+IZZ'], 'same'), (['+ZZZ'], 'compatible'), (['+XXX'], 'compatible'),
    (['+XII'], 'noncommuting'), (['-ZZI'], 'never'), (['-ZIZ'], 'never'), ([], 'inside')])
def test_the_verdicts_on_the_repetition_code(keeps, verdict):
    assert _side(['+ZZI', '+IZZ'], (0, 1, 2), keeps, (0, 1, 2))[0] == verdict


def test_qubits_are_matched_by_label_not_by_position():
    # Z on qubit 2 then qubit 0 is the check Z0 Z2 of the code, whatever the order of the wires
    assert _side(['+ZIZ'], (0, 1, 2), ['+ZIZ'], (2, 1, 0))[0] == 'same'
    assert _side(['+ZZI'], (0, 1, 2), ['+ZZI'], (2, 1, 0))[0] == 'compatible'      # Z2 Z1 is not a check


def _random_block(rng, n, plug_inputs):
    """A random Clifford map on n wires; some inputs (or outputs) plugged by Z or X states (effects)."""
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
    ends = list(g.inputs()) if plug_inputs else list(g.outputs())
    plugged = [b for b in ends if rng.random() < .4]
    for b in plugged:
        g.set_type(b, VertexType.Z if rng.random() < .5 else VertexType.X)
        g.set_phase(b, Fraction(rng.choice([0, 1])))
    if plug_inputs:
        g.set_inputs(tuple(b for b in g.inputs() if b not in plugged))
    else:
        g.set_outputs(tuple(b for b in g.outputs() if b not in plugged))
    return g


def test_never_is_exactly_when_the_two_blocks_compose_to_zero():
    # two random Clifford blocks on the same wires: the composite is zero exactly when a check has opposite
    # signs on the two sides (and every check commutes, or not: the rule does not need it)
    rng = random.Random(6)
    nevers = 0
    for _ in range(150):
        n = rng.randint(1, 3)
        d1, d2 = _random_block(rng, n, True), _random_block(rng, n, False)
        s1, s2 = clifford_supports(d1), clifford_supports(d2)
        if s1.zero or s2.zero:
            continue
        left = BlockSupports('a', (), tuple(range(n)), list(s1.input_stabilizers), list(s1.output_stabilizers))
        right = BlockSupports('b', tuple(range(n)), (), list(s2.input_stabilizers), list(s2.output_stabilizers))
        verdict = _compare(left, right)[0]
        m1 = np.asarray(d1.to_matrix(preserve_scalar=True)).reshape(2 ** n, -1)
        m2 = np.asarray(d2.to_matrix(preserve_scalar=True)).reshape(-1, 2 ** n)
        assert (verdict == 'never') == np.allclose(m2 @ m1, 0, atol=1e-9)
        nevers += verdict == 'never'
    assert nevers > 5
