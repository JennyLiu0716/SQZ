"""Short notebook helpers for the folded-H framed ZX diagrams."""

from __future__ import annotations

import matplotlib.pyplot as plt
from pyzx.circuit import Circuit
from pyzx.circuit.gates import HAD
from pyzx.graph.base import BaseGraph
from pyzx.symbolic import new_var

import interactive_fold_h_3d as fth
from zxqec.codes import PauliString, phase_sum
from zxqec.codes.decoder_extraction import (
    extract_decoder_linear_map,
    extract_syndrome_encoder,
)
from zxqec.qprogram import QProgram
from zxqec.spacetime import (
    Topology,
    draw_graph,
    draw_graph_3d,
    draw_program,
    draw_program_3d,
)


SYNDROME_PANELS = ((2, 'Z'), (3, 'X'), (5, 'Z'), (6, 'X'))


class FoldHFramed:
    """Build and draw the E; P; D diagrams for the folded-H protocol."""

    def __init__(self) -> None:
        self.program = fth.build_program(
            prepare_when_used=True,
            post_select_encoder=True,
            cross_inside=True,
        )
        self.code = self.program.code_at(6)
        self.encoder = extract_syndrome_encoder(
            self.code, self.program, (2, 3), conjugate_by_h=True
        )
        self.decoder = extract_decoder_linear_map(
            self.code, self.program, (5, 6)
        )
        self.physical = self._physical_program()
        self.physical_level = self.physical.group_stages(
            [(i, i, str(self.physical.stage(i)), None, None)
             for i in range(self.physical.num_stages)],
            one_level=True,
        )

    def _physical_program(self) -> QProgram:
        program = QProgram(
            self.program.qubits,
            bits=self.program.bits,
            topology=self.program.topology,
            initial_states={
                **{q: '0' for q in range(1, 10)},
                18: '0',
                **{a: '+' for a in fth.X_ANC + fth.Z_ANC},
            },
            prepare_when_used=True,
        )
        for stage in self.program.stages[1:7]:
            if stage.kind == 'permutation':
                program.add_permutation(
                    stage.perm, name=stage.name, visible=stage.visible,
                    cross_inside=stage.cross_inside,
                )
            else:
                program.add_circuit(stage.circuit, name=stage.name)
        return program

    def projector(self, stage: int, kind: str) -> tuple[BaseGraph, Topology]:
        code = self.program.code_at(stage - 1)
        stabilizers = []
        supports = []
        for outcome, operator in sorted(
            self.program.measured_operators(stage).items(),
            key=lambda item: int(item[0][item[0].index('[') + 1:-1]),
        ):
            operator = operator.restricted(list(code.qubits))
            stabilizers.append(PauliString(
                operator.x, operator.z,
                phase_sum((operator.sign, new_var(outcome, True))),
            ))
            paulis = operator.x if kind == 'X' else operator.z
            supports.append([
                code.qubits[i] for i, value in enumerate(paulis) if value
            ])

        graph = code.measurement(kind, stabilizers=stabilizers)
        topology = Topology(2)
        for i, qubit in enumerate(code.qubits):
            topology.add_node(i, fth.COORDS[qubit])
        check_vertices = [
            v for v in graph.vertices() if graph.qubit(v) == code.n
        ]
        for i, (vertex, support) in enumerate(zip(check_vertices, supports)):
            graph.set_qubit(vertex, code.n + i)
            points = [fth.COORDS[qubit] for qubit in support]
            topology.add_node(
                code.n + i,
                tuple(sum(point[axis] for point in points) / len(points)
                      for axis in range(2)),
            )
        return graph, topology

    def _map_topology(self, graph: BaseGraph) -> Topology:
        topology = Topology(2)
        qubits = sorted({graph.qubit(v) for v in graph.vertices()})
        for qubit in qubits:
            if 0 <= qubit < self.code.n:
                point = fth.COORDS[qubit + 1]
            else:
                vertices = [
                    v for v in graph.vertices() if graph.qubit(v) == qubit
                ]
                neighbours = {
                    graph.qubit(w)
                    for v in vertices
                    for w in graph.neighbors(v)
                    if 0 <= graph.qubit(w) < self.code.n
                }
                points = [fth.COORDS[q + 1] for q in neighbours]
                point = tuple(
                    sum(p[axis] for p in points) / len(points)
                    for axis in range(2)
                ) if points else (float(qubit), 0.0)
            topology.add_node(qubit, point)
        return topology

    def _draw_3d(
        self, graph: BaseGraph, title: str, topology: Topology
    ) -> None:
        fig = draw_graph_3d(
            graph, topology, show_topology=False,
            show_phases=True, hadamard_boxes=True, figsize=(7, 5),
        )
        fig.suptitle(title)
        display(fig)
        plt.close(fig)

    def draw_physical(self) -> None:
        fig = draw_program(
            self.physical, level=self.physical_level, labels_above=True,
            h_edge_draw='box', figsize=(17, 5), labels=False,
        )
        fig.suptitle('Physical level: P', y=1.02)
        display(fig)
        plt.close(fig)
        fig = draw_program_3d(
            self.physical, level=self.physical_level, hadamard_boxes=True,
            figsize=(12, 8),
        )
        fig.suptitle('Physical level: P', y=1.02)
        display(fig)
        plt.close(fig)

    def draw_syndrome_panels(self) -> None:
        for stage, kind in SYNDROME_PANELS:
            graph, topology = self.projector(stage, kind)
            self._draw_3d(graph, str(self.program.stage(stage)), topology)

    def _as_image(self, figure: object) -> object:
        from io import BytesIO
        from matplotlib.image import imread

        stream = BytesIO()
        figure.savefig(stream, format='png', bbox_inches='tight')
        plt.close(figure)
        stream.seek(0)
        return imread(stream)

    def draw_physical_level(self) -> None:
        diagrams = [
            draw_graph(self.encoder, time_axis=True, show_time=False,
                       h_edge_draw='box', figsize=(6, 4), labels=False),
            draw_program(
                self.physical, level=self.physical_level, labels_above=True,
                h_edge_draw='box', figsize=(15, 5), labels=False,
            ),
            draw_graph(self.decoder, time_axis=True, show_time=False,
                       h_edge_draw='box', figsize=(6, 4), labels=False),
        ]
        images = [self._as_image(figure) for figure in diagrams]
        fig, axes = plt.subplots(
            1, 3, figsize=(21, 6), gridspec_kw={'width_ratios': (1.5, 4, 1.5)}
        )
        titles = (
            'E: extracted encoder',
            'P: physical circuit',
            'D: extracted decoder',
        )
        for axis, image, title in zip(axes, images, titles):
            axis.imshow(image)
            axis.set_title(title)
            axis.axis('off')
        fig.suptitle('Level 1 — physical level: E; P; D')
        fig.tight_layout()
        display(fig)
        plt.close(fig)

    def draw_gadget_level(self) -> None:
        diagrams: list[tuple[str, BaseGraph, Topology]] = [
            ('E: encoder', self.encoder, self._map_topology(self.encoder)),
            (
                'P: transversal H',
                self.program.stage_graph(1),
                self.program.topology,
            ),
        ]
        for stage, kind in SYNDROME_PANELS[:2]:
            graph, topology = self.projector(stage, kind)
            diagrams.append((str(self.program.stage(stage)), graph, topology))
        diagrams.append((
            'P: physical turn',
            self.program.stage_graph(4),
            self.program.topology,
        ))
        for stage, kind in SYNDROME_PANELS[2:]:
            graph, topology = self.projector(stage, kind)
            diagrams.append((str(self.program.stage(stage)), graph, topology))
        diagrams.append((
            'D: decoder', self.decoder, self._map_topology(self.decoder)
        ))

        fig = plt.figure(figsize=(20, 10))
        for index, (title, graph, topology) in enumerate(diagrams, start=1):
            axis = fig.add_subplot(2, 4, index, projection='3d')
            draw_graph_3d(
                graph, topology, ax=axis, finish=False, show_topology=False,
                show_phases=True, hadamard_boxes=True,
            )
            axis.set_title(title, fontsize=9)
        fig.suptitle('Level 2 — gadget level', y=0.98)
        fig.tight_layout()
        display(fig)
        plt.close(fig)

    def draw_logical_level(self) -> None:
        logical_h = Circuit(1)
        logical_h.add_gate(HAD(0))
        fig = draw_graph(
            logical_h.to_graph(), time_axis=False, show_time=False,
            h_edge_draw='box', figsize=(5, 3), labels=False,
        )
        fig.suptitle('Level 3 — logical level: H')
        display(fig)
        plt.close(fig)


def display(value: object) -> None:
    from IPython.display import display as ipython_display

    ipython_display(value)
