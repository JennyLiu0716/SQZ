"""program_noise: circuit-level noise placed on a program, with no circuit file.

Checked against two things it does not share code with: Stim's fault distance (circuit_distance, programs without
T), and the file path (the program written by the tool's own writer, read back by program_from_stim and
circuit_noise), which puts each noise line on a place by its own rules; there every location must get the same
verdicts, T gates included.
"""
import os
import sys
from collections import Counter

import pytest
from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, HAD, Measurement, PostSelect, Reset, T

from zxqec.qprogram import (QProgram, circuit_distance, circuit_noise, error_formulas, program_from_stim,
                            program_noise)
from zxqec.qprogram.distance import _stage_lines

HERE = os.path.dirname(__file__)


def _circuit(n, bits, gates):
    c = Circuit(n, bit_amount=bits)
    for g in gates:
        c.add_gate(g)
    return c


def _small():
    # two qubits in |0>: H, CNOT, T on the target, CNOT back, H, both measured; qubit 1 waits for 1 step
    p = QProgram(2, bits=2, initial_states={0: '0', 1: '0'})
    p.add_circuit(_circuit(2, 2, [HAD(0), CNOT(0, 1), T(1), CNOT(0, 1), HAD(0), Measurement(0, 0),
                                  Measurement(1, 1)]), name='s')
    return p


def _reused():
    # a measured qubit used again without a reset, then measured again; a fed-forward X; a reset of a used qubit
    from zxqec.qprogram import ParityControlled
    p = QProgram(3, bits=3, initial_states={0: '0', 1: '0', 2: '+'})
    p.add_circuit(_circuit(3, 3, [HAD(0), CNOT(0, 1), Measurement(1, 0), CNOT(1, 2), Measurement(1, 2),
                                  ParityControlled('X', 0, ['c[0]']), T(2), Reset(1), CNOT(2, 1), HAD(2),
                                  Measurement(2, 1)]), name='s')
    return p


def _as_file(program, p):
    """The program with the tool's 'full' noise, as a circuit file: the preparations with their errors, then the
    lines of the writer that circuit_distance uses (T kept, without noise there)."""
    lines, records = [], []
    for q, state in sorted(program._initial_states.items()):
        lines += (['R {}'.format(q), 'X_ERROR({}) {}'.format(p, q)] if state == '0'
                  else ['RX {}'.format(q), 'Z_ERROR({}) {}'.format(p, q)])
    stage = None
    for s, line in _stage_lines(program, 0, program.num_stages - 1, 'full', p, keep=('T',)):
        if stage != s:
            lines.append('TICK')
            stage = s
        if isinstance(line, str):
            lines.append(line)
        elif line[0] == 'M':
            lines.append('M {}'.format(line[1]))
            records.append(line[2])
        else:
            _, pauli, target, bits = line
            for b in bits:
                back = len(records) - max(i for i, r in enumerate(records) if r == b)
                lines.append('C{} rec[-{}] {}'.format(pauli, back, target))
    return '\n'.join(lines) + '\n'


def _profile(noise, skip_t=False):
    # per location: its channel, qubits and verdicts (the order inside a time step differs between the two ways)
    out = Counter()
    for loc in noise.locations:
        if skip_t and loc.where.split(': ', 1)[-1].startswith(('T(', 'T*(')):
            continue
        verdicts = Counter(noise.formulas.classify(f) for f in loc.faults) if loc.faults else {'nothing': 1}
        out['X_ERROR' if loc.channel == 'M' else loc.channel, loc.qubits, tuple(sorted(verdicts.items()))] += 1
    return out


def _same_as_the_file(program, **kw):
    mine = program_noise(program, 0.001, **kw)
    text = _as_file(program, 0.001)
    theirs = circuit_noise(error_formulas(program_from_stim(text)[0], **kw), text)
    n_t = sum(type(g).__name__ == 'T' for st in program.stages if st.kind == 'circuit' for g in st.circuit.gates)
    assert len(mine.locations) == len(theirs.locations) + n_t           # the file has no noise after T
    assert _profile(mine, skip_t=True) == _profile(theirs)
    return mine


def test_a_small_program_by_hand():
    noise = program_noise(_small(), 0.001, final_check=False)
    # one gate per time step (no layers): 2 preparations; 5 gates (3 + 15 + 3 + 15 + 3 faults); qubit 1 waits during
    # both H and the measurement of qubit 0, qubit 0 during the T; then the 2 measurements
    assert noise.counts() == {'gate': (5, 39, 0), 'idle': (4, 12, 0), 'reset': (2, 2, 0), 'measurement': (2, 2, 0)}
    ef = noise.formulas
    start = {pl.qubit: pl.index for pl in ef.places if pl.name == 'start'}
    prep, = [loc for loc in noise.locations if loc.kind == 'reset' and loc.qubits == (1,)]
    assert prep.faults == ({start[1]: 'X'},)                          # an X on |0> before the qubit's first gate
    m0, m1 = [loc for loc in noise.locations if loc.kind == 'measurement']
    second_h, = [pl.index for pl in ef.places if (pl.stage, pl.gate, pl.qubit) == (0, 4, 0)]
    assert m0.faults == ({second_h: 'X'},)                            # an X after the last gate on qubit 0
    _same_as_the_file(_small(), final_check=False)


def test_a_measured_qubit_used_again_and_a_reset():
    noise = _same_as_the_file(_reused(), final_check=False)
    assert {loc.kind for loc in noise.locations} == {'gate', 'idle', 'reset', 'measurement'}
    with pytest.raises(NotImplementedError, match='measured twice'):
        p = QProgram(1, bits=2, initial_states={0: '0'})
        p.add_circuit(_circuit(1, 2, [HAD(0), Measurement(0, 0), Measurement(0, 1)]), name='s')
        program_noise(p, 0.001, final_check=False)


def test_preparations_can_be_left_out():
    with_prep = program_noise(_small(), 0.001, final_check=False)
    without = program_noise(_small(), 0.001, final_check=False, preparations=False)
    assert len(with_prep.locations) - len(without.locations) == 2
    assert without.counts()['reset'] == (0, 0, 0)


def _fold_h(miswired=False):
    sys.path.insert(0, os.path.join(HERE, '..', 'examples'))
    import interactive_fold_h_3d as fth
    return fth.build_program(miswired=miswired)


def _first_stages(program, last):
    # stages 0..last of a program: circuit_distance stops at its last stage, program_noise runs the rest perfectly
    out = QProgram(program.qubits, bits=program.bits, topology=program.topology,
                   mapping=dict(enumerate(program.stages[0].mapping)), gate_durations=program.gate_durations,
                   initial_states=program._initial_states, prepare_when_used=program._prepare_when_used)
    for st in program.stages[:last + 1]:
        if st.kind == 'permutation':
            out.add_permutation(list(st.perm), name=st.name, visible=st.visible, cross_inside=st.cross_inside)
        else:
            out.add_circuit(_circuit(program.qubits, program.bits, st.circuit.gates), name=st.name)
    return out


@pytest.mark.parametrize('miswired, distance', [(False, 2), (True, 1)], ids=['fold-H', 'fold-H miswired'])
def test_single_faults_agree_with_stim_on_fold_h(miswired, distance):
    # stages 1-6 as circuit_distance cuts them, preparations without errors as there; pairs (distance 2 for the
    # right wiring, checked by hand) take a minute, so here only whether one fault is enough
    program = _fold_h(miswired)
    assert circuit_distance(program, 1, 6).distance == distance
    noise = program_noise(_first_stages(program, 6), 0.001, 1, 6, preparations=False)
    assert (noise.lowest_wrong(1)[0] == 1) == (distance == 1)
    assert len(noise.locations) == sum(1 for _s, line in _stage_lines(program, 1, 6, 'full', 0.001)
                                       if isinstance(line, str) and line.startswith(('DEPOLARIZE', 'X_ERROR'))
                                       for _q in range(len(line.split()) - 1 - line.startswith('DEPOLARIZE2')))


def test_the_fault_distance_of_code_switching_is_stims():
    # all 4 stages, so nothing is cut; Stim finds 1 there (a fault before the switch that no check sees)
    sys.path.insert(0, os.path.join(HERE, '..', 'examples'))
    import interactive_levels as il
    program = il.build(False, True)
    program = program[0] if isinstance(program, tuple) else program
    assert program.num_stages == 4 and circuit_distance(program, 0, 3).distance == 1
    noise = program_noise(program, 0.001, preparations=False)
    assert noise.lowest_wrong(2)[0] == 1


def test_every_location_of_d3_cultivation_with_t_agrees_with_the_file():
    sys.path.insert(0, os.path.join(HERE, '..', 'examples'))
    import interactive_levels as il
    program = il.build(True)
    program = program[0] if isinstance(program, tuple) else program
    noise = _same_as_the_file(program, code_out=program.code_at(program.num_stages - 1).data())
    assert len(noise.locations) == 3103 and noise.lowest_wrong(1)[0] is None


def test_what_is_refused():
    p = QProgram(2, bits=1, initial_states={0: '0', 1: '0'})
    p.add_circuit(_circuit(2, 1, [HAD(0), CNOT(0, 1), PostSelect(1, '0')]), name='s')
    with pytest.raises(NotImplementedError):
        program_noise(p, 0.001, final_check=False)                  # error_formulas has no post-selection
    with pytest.raises(ValueError):
        program_noise(_small(), 0.001, 1, 0)
