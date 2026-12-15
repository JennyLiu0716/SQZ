"""Circuit-level idle, reset, and readout noise in zxqec.qprogram.distance."""

from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, HAD, Measurement, Reset, SWAP

from zxqec.qprogram import QProgram
from zxqec.qprogram.distance import _stage_lines


def test_full_noise_adds_idle_reset_and_readout_locations():
    program = QProgram(3, bits=1, initial_states={q: '0' for q in range(3)})
    circuit = Circuit(3, bit_amount=1)
    circuit.add_gate(CNOT(0, 1))
    circuit.add_gate(Reset(2))
    circuit.add_gate(HAD(0))
    circuit.add_gate(Measurement(0, result_bit=0))
    program.add_circuit(circuit)

    lines = [line for _, line in _stage_lines(program, 0, 0, 'full', 0.001)]
    assert lines == [
        'CX 0 1',
        'DEPOLARIZE2(0.001) 0 1',
        'DEPOLARIZE1(0.001) 2',
        'R 2',
        'X_ERROR(0.001) 2',
        'DEPOLARIZE1(0.001) 0',
        'DEPOLARIZE1(0.001) 1',
        'H 0',
        'DEPOLARIZE1(0.001) 0',
        'DEPOLARIZE1(0.001) 1',
        'DEPOLARIZE1(0.001) 2',
        'X_ERROR(0.001) 0',
        ('M', 0, 'c[0]'),
        'DEPOLARIZE1(0.001) 1',
        'DEPOLARIZE1(0.001) 2',
    ]


def test_permutation_stage_adds_idle_noise_for_each_tick():
    program = QProgram(2, initial_states={q: '0' for q in range(2)})
    circuit = Circuit(2)
    circuit.add_gate(HAD(0))
    program.add_circuit(circuit)
    program.add_permutation([1, 0], cross_inside=True)

    lines = [line for _, line in _stage_lines(program, 1, 1, 'full', 0.001)]
    assert lines == [
        'DEPOLARIZE1(0.001) 0',
        'DEPOLARIZE1(0.001) 1',
        'DEPOLARIZE1(0.001) 0',
        'DEPOLARIZE1(0.001) 1',
    ]


def test_full_noise_supports_two_qubit_swap_gates():
    program = QProgram(2, initial_states={q: '0' for q in range(2)})
    circuit = Circuit(2)
    circuit.add_gate(SWAP(0, 1))
    program.add_circuit(circuit)

    lines = [line for _, line in _stage_lines(program, 0, 0, 'full', 0.001)]
    assert lines == [
        'CX 0 1', 'DEPOLARIZE2(0.001) 0 1',
        'CX 1 0', 'DEPOLARIZE2(0.001) 0 1',
        'CX 0 1', 'DEPOLARIZE2(0.001) 0 1',
    ]
