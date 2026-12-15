"""The decoder D read from the last rounds of checks (zxqec.codes.decoder_extraction), and the same D as a circuit
(encoder_dagger_decoder_circuit): D is the adjoint of the encoder whose signs are the results, for every value of them."""
import os
import sys

import pytest
from pyzx import Graph, VertexType
from pyzx.circuit import Circuit
from pyzx.circuit.gates import NOT, Z
from pyzx.symbolic import new_var

from zxqec.codes import PauliString, clifford_tableau, code_of, phase_sum
from zxqec.codes.decoder_extraction import extract_decoder_linear_map, syndrome_stabilizers
from zxqec.codes.encoder_extraction import encoder_dagger_decoder_circuit, extract_css_encoder
from zxqec.codes.logical import glue
from zxqec.gpf import phases_modulo, reduce_gpf
from zxqec.qprogram import QProgram
from zxqec.spacetime.subdiagram import set_logical_qubit


def _css(logical_x, x_checks):
    """The CSS code with these logical X operators and X checks (rows of bits)."""
    n = len(logical_x[0])
    g = Graph()
    on_qubit = [g.add_vertex(VertexType.X, j, 2) for j in range(n)]
    outs = [g.add_vertex(VertexType.BOUNDARY, j, 3) for j in range(n)]
    for a, b in zip(on_qubit, outs):
        g.add_edge((a, b))
    ins = []
    for i, row in enumerate(logical_x + x_checks):
        z = g.add_vertex(VertexType.Z, i, 1)
        if i < len(logical_x):
            ins.append(g.add_vertex(VertexType.BOUNDARY, i, 0))
            g.add_edge((ins[-1], z))
        for j, c in enumerate(row):
            if c == '1':
                g.add_edge((z, on_qubit[j]))
    g.set_inputs(tuple(ins))
    g.set_outputs(tuple(outs))
    return code_of(g)


def _wires(boundary, g, labels):
    for b, q in zip(boundary, labels):
        set_logical_qubit(g, b, q)
    return g


def _action(g):
    """Where the map sends each logical X and Z, as text, modulo its detectors; None for the zero map."""
    res = reduce_gpf(g)
    if res.is_zero:
        return None
    text = clifford_tableau(phases_modulo(res.to_graph(), res.detectors)).describe()
    return ' '.join(text.split('\n', 1)[1].split())


CODES = {'[[4,2,2]]': (['1100', '1010'], ['1111']),
         '[[7,1,3]]': (['1111111'], ['1010101', '0110011', '0001111']),
         '[[8,3,2]]': (['11110000', '11001100', '10101010'], ['11111111']),
         'Shor': (['111000000'], ['111111000', '000111111'])}


@pytest.mark.parametrize('name', sorted(CODES))
def test_the_decoder_circuit_undoes_the_signed_encoder_for_every_sign(name):
    pytest.importorskip('stim')
    code = _css(*CODES[name])
    signed = [PauliString(s.x, s.z, phase_sum((s.sign, new_var('s[{}]'.format(i), True))))
              for i, s in enumerate(code.stabilizers)]
    circuit = encoder_dagger_decoder_circuit(code, signed, ['m[{}]'.format(i) for i in range(code.n - code.k)],
                                             total_qubits=code.n, data_qubits=range(code.n))
    p = QProgram(code.n)
    p.add_circuit(circuit, name='D')
    encoder = extract_css_encoder(code, signed)
    _wires(encoder.outputs(), encoder, range(code.n))
    one = lambda i, pauli: '{}{} -> +{}'.format(pauli, i, 'I' * i + pauli + 'I' * (code.k - i - 1))
    # the identity on the logical qubits, with no sign left that depends on s[...]
    assert _action(glue(encoder, p.prefix_graph(0))) == ' '.join(
        one(i, pauli) for i in range(code.k) for pauli in 'XZ')


@pytest.fixture(scope='module')
def fold_h():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'examples'))
    import interactive_fold_h_3d as fth
    return fth.build_program(prepare_when_used=True, post_select_encoder=True, cross_inside=True)


def _decoders(p):
    """D from the last two rounds (stages 5 and 6), and the plain E^dagger of the code after them."""
    code = p.code_at(6)
    d = extract_decoder_linear_map(code, p, (5, 6))
    e = code.encoder().adjoint()
    return code, _wires(d.inputs(), d, code.qubits), _wires(e.inputs(), e, code.qubits)


def test_the_signs_of_d_are_the_results_of_the_last_rounds(fold_h):
    code = fold_h.code_at(6)
    signs = [str(s.sign) for s in syndrome_stabilizers(fold_h, code, (5, 6))]
    assert signs == ['c[{}]'.format(i) for i in range(13, 21)]


def test_fold_h_without_its_last_stage_is_exactly_h_with_either_decoder(fold_h):
    # the Pauli frame of the whole program is made by stage 7, the circuit that decodes, not by the choice D or E^dagger
    _, d, e = _decoders(fold_h)
    before = fold_h.prefix_graph(6)
    assert _action(glue(before, d)) == _action(glue(before, e)) == 'X0 -> +Z Z0 -> +X'
    assert _action(fold_h.prefix_graph(7)) == 'X0 -> +Z Z0 -> (-1)^(c[26] + c[29] + c[32])X'


@pytest.mark.parametrize('kind', ['X', 'Z'])
def test_after_an_error_before_the_last_round_d_still_decodes_and_the_decoder_with_all_signs_plus_does_not(fold_h, kind):
    # e is E^dagger of the code read without the error, so its signs are all +
    code, d, e = _decoders(fold_h)
    before, rounds = fold_h.prefix_graph(4), fold_h.stages_graph(5, 6, classical=False)
    logical, = code.logical_z if kind == 'X' else code.logical_x
    for j, q in enumerate(code.qubits):
        c = Circuit(code.n)
        c.add_gate(NOT(j) if kind == 'X' else Z(j))
        error = c.to_graph()
        _wires(error.inputs(), error, code.qubits)
        _wires(error.outputs(), error, code.qubits)
        run = glue(glue(before, error), rounds)
        assert _action(glue(run, e)) is None
        # D reads the fixed logical operators: an error on one of them stays, as a logical Pauli after H
        flips = bool((logical.z if kind == 'X' else logical.x)[j])
        want = {'X': 'X0 -> {}Z Z0 -> +X', 'Z': 'X0 -> +Z Z0 -> {}X'}[kind].format('-' if flips else '+')
        assert _action(glue(run, d)) == want, q


@pytest.mark.parametrize('kind, qubit', [('X', 1), ('X', 2), ('Z', 1), ('Z', 5)])
def test_d_is_the_decoder_of_question_2_read_from_the_program_with_the_error(fold_h, kind, qubit):
    # Question 2 reads the code again, with its signs, from the program that has the error; D is one diagram for
    # all errors before the last round
    p = fold_h
    q = QProgram(p.qubits, bits=p.bits, topology=p.topology, prepare_when_used=True,
                 initial_states=dict(p._initial_states))
    for st in p.stages[:7]:
        if st.index == 5:
            c = Circuit(p.qubits, bit_amount=p.bits)
            c.add_gate(NOT(qubit) if kind == 'X' else Z(qubit))
            q.add_circuit(c, name='error')
        if st.kind == 'permutation':
            q.add_permutation(st.perm, name=st.name, visible=st.visible, cross_inside=st.cross_inside)
        else:
            q.add_circuit(st.circuit, name=st.name)
    code = q.code_at(7)
    assert any(s.sign for s in code.stabilizers)                        # the error flips a check
    theirs = code.encoder().adjoint()
    _wires(theirs.inputs(), theirs, code.qubits)
    _, d, _ = _decoders(p)
    assert _action(glue(q.prefix_graph(7), theirs)) == _action(glue(q.prefix_graph(7), d)) is not None


@pytest.mark.parametrize('kind, where, zero', [('X', 'inside', True), ('Z', 'inside', False),
                                               ('X', 'after', True), ('Z', 'after', True)])
def test_d_needs_a_last_round_without_errors(fold_h, kind, where, zero):
    # an error after a check changes the sign of the state but not the result that D uses, so D gives zero
    code, d, _ = _decoders(fold_h)
    c = Circuit(code.n)
    c.add_gate(NOT(0) if kind == 'X' else Z(0))
    error = c.to_graph()
    _wires(error.inputs(), error, code.qubits)
    _wires(error.outputs(), error, code.qubits)
    if where == 'inside':                                               # between the Z checks and the X checks
        run = glue(glue(fold_h.prefix_graph(5), error), fold_h.stages_graph(6, 6, classical=False))
    else:
        run = glue(fold_h.prefix_graph(6), error)
    assert (_action(glue(run, d)) is None) == zero
