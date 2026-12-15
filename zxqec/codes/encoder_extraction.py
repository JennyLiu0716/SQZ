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

"""Extract CSS encoders with Boolean-parameterized stabilizer signs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, HAD, Measurement, NOT, Reset, S, SWAP, Z
from pyzx.graph.base import BaseGraph

from .code import StabilizerCode
from .gf2 import as_matrix, rank, rref
from .pauli import PauliString, phase_sum

__all__ = [
    'boolean_bialgebra_phase',
    'generalized_bialgebra_phases',
    'extract_css_encoder',
    'encoder_dagger_decoder_circuit',
]


def boolean_bialgebra_phase(left: Any, right: Any) -> Any:
    """Return the scalar phase ``left * right`` (in units of pi) in Boolean
    bialgebra.

    The Boolean variables in a generalized bialgebra rewrite are idempotent, so
    ``x * x`` is ``x``. PyZX's Boolean ``Term`` and ``Poly`` implement this
    arithmetic and reduce coefficients modulo two.
    """
    for phase in (left, right):
        if isinstance(phase, (int, np.integer, bool)):
            is_boolean = int(phase) in (0, 1)
        else:
            terms = getattr(phase, 'terms', None)
            is_boolean = terms is not None and all(
                coefficient in (0, 1)
                and all(variable.is_bool for variable, _ in term.vars)
                for coefficient, term in terms
            )
        if not is_boolean:
            raise ValueError('generalized bialgebra phases must be Boolean')
    return left * right


def generalized_bialgebra_phases(
    left: Any, right: Any
) -> tuple[tuple[Any, Any], tuple[Any, Any], Any]:
    """Return copied spider phases and the scalar phase for one rewrite."""
    return (left, left), (right, right), boolean_bialgebra_phase(left, right)


def _validate_stabilizers(
    code: StabilizerCode, stabilizers: Sequence[PauliString]
) -> None:
    if not code.is_css:
        raise ValueError(
            'CSS encoder extraction requires a CSS stabilizer code'
        )
    if len(stabilizers) != code.n - code.k:
        raise ValueError('expected {} independent stabilizers, got {}'.format(
            code.n - code.k, len(stabilizers)))
    for stabilizer in stabilizers:
        if stabilizer.n != code.n:
            raise ValueError('stabilizer has {} qubits; expected {}'.format(
                stabilizer.n, code.n))
        if any(x and z for x, z in zip(stabilizer.x, stabilizer.z)):
            raise ValueError('CSS stabilizers must be purely X- or Z-type')
        variables = getattr(stabilizer.sign, 'free_vars', lambda: set())()
        for variable in variables:
            if not variable.is_bool:
                raise ValueError('stabilizer signs must use Boolean variables')

    for i, left in enumerate(stabilizers):
        if any(not left.commutes_with(right)
               for right in stabilizers[i + 1:]):
            raise ValueError('stabilizers must commute')
    generator_rows = as_matrix([p.symplectic for p in stabilizers], 2 * code.n)
    if rank(generator_rows) != code.n - code.k:
        raise ValueError('stabilizers must be linearly independent')
    code_rows = as_matrix([p.symplectic for p in code.stabilizers], 2 * code.n)
    if rank(np.vstack((generator_rows, code_rows))) != code.n - code.k:
        raise ValueError('stabilizers must generate the code tableau')


def extract_css_encoder(
    code: StabilizerCode,
    stabilizers: Sequence[PauliString] | None = None,
    checks: str = 'X',
) -> BaseGraph:
    """Build the CSS encoder graph from a tableau and its signed generators.

    The tableau's CSS normal form is the endpoint of the extraction in
    Proposition 6.2. The repository's :meth:`StabilizerCode.encoder` constructs
    that graph, including Boolean phases on the stabilizer spiders. The
    generalized-bialgebra scalar is global and the encoder is defined up to a
    non-zero scalar, so it does not change this graph's logical action.
    """
    generators = list(code.stabilizers if stabilizers is None else stabilizers)
    _validate_stabilizers(code, generators)
    return code.encoder(checks=checks, stabilizers=generators)


def _linear_solution(
    matrix: np.ndarray, signs: Sequence[Any], n: int
) -> list[Any]:
    """Solve ``matrix @ x = signs`` with free correction bits set to zero."""
    if not signs:
        return [0] * n
    _, pivots, transform = rref(matrix, track=True)
    if len(pivots) != len(signs):
        raise ValueError('stabilizer generators must be linearly independent')
    solution: list[Any] = [0] * n
    for row, pivot in enumerate(pivots):
        solution[pivot] = phase_sum(
            signs[index] for index, coefficient in enumerate(transform[row])
            if coefficient
        )
    return solution


def _parity_correction(phase: Any) -> tuple[int, list[str]]:
    constant = 0
    names: list[str] = []
    for coefficient, term in getattr(phase, 'terms', ()):
        if int(coefficient) % 2 == 0:
            continue
        if not term.vars:
            constant ^= 1
            continue
        if (len(term.vars) != 1 or term.vars[0][1] != 1
                or not term.vars[0][0].is_bool):
            raise ValueError(
                'decoder corrections must be affine Boolean functions'
            )
        names.append(term.vars[0][0].name)
    return constant, names


def _stim_pauli(pauli: PauliString) -> Any:
    import stim

    return stim.PauliString('+' + pauli.letters)


def _add_stim_clifford(
    circuit: Circuit, operation: Any, data_qubits: Sequence[int]
) -> None:
    name = operation.name
    targets = [target.value for target in operation.targets_copy()]
    if name == 'H':
        for target in targets:
            circuit.add_gate(HAD(data_qubits[target]))
    elif name in ('S', 'S_DAG'):
        for target in targets:
            circuit.add_gate(
                S(data_qubits[target], adjoint=name == 'S_DAG')
            )
    elif name == 'CX':
        if len(targets) % 2:
            raise ValueError('Stim CX operation has an odd number of targets')
        for control, target in zip(targets[::2], targets[1::2]):
            circuit.add_gate(CNOT(data_qubits[control], data_qubits[target]))
    else:
        raise ValueError(
            'unsupported gate in synthesized encoder: {}'.format(name)
        )


def encoder_dagger_decoder_circuit(
    code: StabilizerCode,
    stabilizers: Sequence[PauliString],
    measurement_symbols: Sequence[str],
    *,
    total_qubits: int | None = None,
    bits: int = 0,
    data_qubits: Sequence[int] | None = None,
    output_qubits: Sequence[int] | None = None,
) -> Circuit:
    """Synthesize the signed encoder dagger, measuring only its stabilizer
    outputs.

    The unsigned Clifford is synthesized from the tableau whose Z outputs are
    the logical Z operators followed by the stabilizer generators. The signed
    code is mapped to that unsigned code by parity-controlled Pauli corrections
    derived directly from the Boolean stabilizer signs.
    """
    import stim

    generators = list(stabilizers)
    _validate_stabilizers(code, generators)
    n = code.n
    k = code.k
    if len(measurement_symbols) != n - k:
        raise ValueError(
            'expected {} stabilizer measurement symbols, got {}'.format(
                n - k, len(measurement_symbols)
            )
        )
    wires = tuple(range(n)) if data_qubits is None else tuple(data_qubits)
    if len(wires) != n or len(set(wires)) != n or min(wires, default=0) < 0:
        raise ValueError(
            'data_qubits must name {} distinct non-negative wires'.format(n)
        )
    outputs = wires[:k] if output_qubits is None else tuple(output_qubits)
    if (len(outputs) != k or len(set(outputs)) != k
            or min(outputs, default=0) < 0):
        raise ValueError(
            'output_qubits must name {} distinct non-negative wires'.format(k)
        )
    if set(outputs).intersection(wires[k:]):
        raise ValueError(
            'logical output wires cannot overlap decoder measurement wires'
        )
    qubits = max(total_qubits or 0, max((*wires, *outputs), default=-1) + 1)

    x_generators = [p for p in generators if any(p.x)]
    z_generators = [p for p in generators if any(p.z)]
    # Each correction also commutes with the logical operators (rows with sign
    # 0). Without these rows it is fixed only up to a logical Pauli, and the
    # circuit differs from the adjoint of `extract_css_encoder` by one that
    # depends on the signs.
    x_correction = _linear_solution(
        as_matrix([p.z for p in (*z_generators, *code.logical_z)], n),
        [*(p.sign for p in z_generators), *([0] * k)],
        n,
    )
    z_correction = _linear_solution(
        as_matrix([p.x for p in (*x_generators, *code.logical_x)], n),
        [*(p.sign for p in x_generators), *([0] * k)],
        n,
    )

    circuit = Circuit(qubits, bit_amount=bits)
    for axis, corrections in (('X', x_correction), ('Z', z_correction)):
        for qubit, phase in enumerate(corrections):
            constant, names = _parity_correction(phase)
            target = wires[qubit]
            if constant:
                circuit.add_gate(NOT(target) if axis == 'X' else Z(target))
            if names:
                from ..qprogram.feedforward import ParityControlled

                circuit.add_gate(
                    ParityControlled(axis, target, names)
                )

    logical_z = [_stim_pauli(p) for p in code.logical_z]
    tableau = stim.Tableau.from_stabilizers(
        logical_z + [_stim_pauli(p) for p in generators],
    )
    for operation in tableau.inverse().to_circuit():
        _add_stim_clifford(circuit, operation, wires)
    for data_wire, output_wire in zip(wires[:k], outputs):
        if data_wire != output_wire:
            circuit.add_gate(Reset(output_wire))
            circuit.add_gate(SWAP(data_wire, output_wire))
    for qubit, symbol in zip(wires[k:], measurement_symbols):
        circuit.add_gate(Measurement(qubit, result_symbol=symbol))
    return circuit
