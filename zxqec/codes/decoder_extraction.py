"""Extract Boolean-parametrized CSS maps from syndrome rounds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pyzx.circuit import Circuit
from pyzx.circuit.gates import HAD
from pyzx.graph.base import BaseGraph
from pyzx.symbolic import new_var

from .code import StabilizerCode, code_of
from .encoder_extraction import extract_css_encoder
from .pauli import PauliString, phase_sum

__all__ = [
    'syndrome_stabilizers',
    'extract_syndrome_encoder',
    'extract_decoder_linear_map',
]


def _outcome_number(name: str) -> int:
    return int(name[name.index('[') + 1:-1])


def syndrome_stabilizers(
    program: Any,
    code: StabilizerCode,
    stages: Sequence[int],
    *,
    conjugate_by_h: bool = False,
) -> list[PauliString]:
    """Return measured generators, with their result bits as Boolean signs."""
    stabilizers = []
    for stage in stages:
        measured = program.measured_operators(stage)
        for outcome, operator in sorted(
            measured.items(), key=lambda item: _outcome_number(item[0])
        ):
            operator = operator.restricted(list(code.qubits))
            x, z = (
                (operator.z, operator.x)
                if conjugate_by_h else (operator.x, operator.z)
            )
            stabilizers.append(PauliString(
                x, z, phase_sum((operator.sign, new_var(outcome, True)))
            ))
    return stabilizers


def _hadamard_conjugate(code: StabilizerCode) -> StabilizerCode:
    hadamards = Circuit(code.n)
    for qubit in range(code.n):
        hadamards.add_gate(HAD(qubit))
    graph = code.encoder()
    graph.compose(hadamards.to_graph())
    return code_of(graph)


def extract_syndrome_encoder(
    code: StabilizerCode,
    program: Any,
    stages: Sequence[int],
    *,
    conjugate_by_h: bool = False,
) -> BaseGraph:
    """Extract the signed encoder map represented by selected syndrome
    rounds.
    """
    target_code = _hadamard_conjugate(code) if conjugate_by_h else code
    stabilizers = syndrome_stabilizers(
        program, code, stages, conjugate_by_h=conjugate_by_h
    )
    return extract_css_encoder(target_code, stabilizers)


def extract_decoder_linear_map(
    code: StabilizerCode,
    program: Any,
    stages: Sequence[int],
) -> BaseGraph:
    """Extract the decoder GPF map from final measured stabilizer signs."""
    return extract_syndrome_encoder(code, program, stages).adjoint()
