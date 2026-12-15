"""The borders between blocks in the drawings: draw_program(..., borders=...) and draw_block_boxes, on the
fold-transversal Hadamard (as built and miswired), the Steane T injection and small programs."""
import os
import sys

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from fractions import Fraction
from pyzx import compare_tensors
from pyzx.circuit import Circuit
from pyzx.circuit.gates import CNOT, HAD, NOT, T, PostSelect
from pyzx.utils import VertexType

from zxqec.qprogram import QProgram
from zxqec.spacetime import block_normal_form, draw_block_boxes, draw_program

from .programs import steane_t_injection

DARK = '#333333'


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _fold_h(**kw):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'examples'))
    import interactive_fold_h_3d as fth
    return fth.build_program(prepare_when_used=True, post_select_encoder=True, cross_inside=True, **kw)


def _lines(ax, color):
    return [ln for ln in ax.lines if ln.get_color() == color]


def _texts(ax):
    return [t.get_text().strip() for t in ax.texts]


def _shading(ax):
    """The block shading of draw_program: axvspan rectangles (alpha 0.15), as (x0, x1)."""
    out = []
    for a in ax.patches:
        if type(a).__name__ in ('Rectangle', 'Polygon') and a.get_alpha() == 0.15:
            xs = a.get_xy()[:, 0] if type(a).__name__ == 'Polygon' else [a.get_x(), a.get_x() + a.get_width()]
            out.append((min(xs), max(xs)))
    return out


def test_soft_borders_run_the_shading_of_two_blocks_into_each_other():
    p = _fold_h()
    rep = p.check_borders(0)
    plain = draw_program(p, 0, figsize=(12, 4))
    fig = draw_program(p, 0, borders=rep, figsize=(12, 4))
    ax = fig.axes[0]
    assert len(ax.images) == 7 and not _lines(ax, DARK)            # every border fits: seven gradients
    # the gradient replaces the shading where it is drawn: it is opaque, in the colours the shading shows, and
    # overlaps the shading next to it by a hair only (so that no seam shows in a PDF viewer)
    for im in ax.images:
        x0, x1 = im.get_extent()[:2]
        hair = 0.08 / 1.16 * (x1 - x0)
        assert im.get_array().shape[-1] == 3
        assert all(b <= x0 + hair + 1e-9 or a >= x1 - hair - 1e-9 for a, b in _shading(ax))
    # and the strips are drawn over the diagram: they do not move the axes
    plain.canvas.draw()
    fig.canvas.draw()
    assert plain.axes[0].get_xlim() == pytest.approx(ax.get_xlim())
    assert plain.axes[0].get_ylim() == pytest.approx(ax.get_ylim())
    # without borders the drawing has no gradient, as before
    assert not plain.axes[0].images


def test_a_hard_border_is_a_dark_line_with_its_verdict():
    p = _fold_h(miswired=True)
    ax = draw_program(p, 0, borders='codes', figsize=(12, 4)).axes[0]
    assert len(_lines(ax, DARK)) == 2 and len(ax.images) == 5
    assert _texts(ax).count('noncommuting') == 2


def test_a_border_that_is_not_exact_is_starred():
    p = steane_t_injection()
    rep = p.check_borders(0)
    ax = draw_program(p, 0, borders=rep, figsize=(12, 4)).axes[0]
    starred = sum(1 for b in rep.borders if b.soft and not b.exact)
    assert starred == 5 and _texts(ax).count('*') == starred
    assert len(_lines(ax, DARK)) == 1                               # the readout of the magic qubits


def test_blocks_draw_only_the_borders_between_the_blocks_drawn():
    p = _fold_h(miswired=True)
    ax = draw_program(p, 0, blocks=[3, 4, 5], borders='codes', figsize=(8, 4)).axes[0]
    assert len(ax.images) == 1 and len(_lines(ax, DARK)) == 1     # 3|4 fits, 4|5 does not; 2|3 and 5|6 cut off


def test_borders_need_a_level_and_a_report_of_that_level():
    p = _fold_h()
    with pytest.raises(ValueError, match='needs a level'):
        draw_program(p, borders='codes')
    with pytest.raises(ValueError, match="'codes' or a BorderReport"):
        draw_program(p, 0, borders='yes')
    rep = p.check_borders(0)
    top = p.level_up(0, 0, 1, 'encode + H')
    with pytest.raises(ValueError, match='for level 0'):
        draw_program(p, top, borders=rep)
    assert len(draw_program(p, top, borders='codes').axes[0].images) == 6


def _boxes(ax):
    return [a for a in ax.patches if type(a).__name__ == 'Rectangle' and a.get_facecolor()[3] == 0
            and a.get_linewidth() == 1.2]


def test_one_box_per_block_and_the_borders_between_them():
    p = _fold_h(miswired=True)
    rep = p.check_borders(0)
    ax = draw_block_boxes(p, 0, borders=rep).axes[0]
    assert len(_boxes(ax)) == 8
    assert len(ax.images) == 5 and len(_lines(ax, DARK)) == 2
    boxes = sorted((b.get_x(), b.get_x() + b.get_width()) for b in _boxes(ax))
    assert all(a[1] < b[0] for a, b in zip(boxes, boxes[1:]))     # side by side, room between them
    ax = draw_block_boxes(p, 0, blocks=[3, 4, 5], borders=rep).axes[0]
    assert len(_boxes(ax)) == 3 and len(ax.images) == 1 and len(_lines(ax, DARK)) == 1
    ax = draw_block_boxes(p, 0, borders=None).axes[0]
    assert len(_boxes(ax)) == 8 and not ax.images and not _lines(ax, DARK)
    with pytest.raises(ValueError):
        draw_block_boxes(p, 0, blocks=[8])


def test_a_non_clifford_block_is_its_clifford_part_with_lollipops():
    p = steane_t_injection()
    g, what = block_normal_form(p, 0, 1)                             # prepare T|+>
    assert what == 'U plus lollipops'
    pops = [v for v in g.vertices() if g.vdata(v, 'box_lollipop') is not None]
    assert len(pops) == 1 and g.phase(pops[0]) == Fraction(1, 4) and g.vertex_degree(pops[0]) == 1
    assert block_normal_form(p, 0, 2)[1] == 'normal form'           # encode magic: Clifford
    ax = draw_block_boxes(p, 0, blocks=[0, 1, 2]).axes[0]
    assert r'$\alpha_{1}$' in [t.get_text() for t in ax.texts]


def _small(stages, n=2, **kw):
    p = QProgram(n, bits=2, **kw)
    for name, gates in stages:
        c = Circuit(n, bit_amount=2)
        for gate in gates:
            c.add_gate(gate)
        p.add_circuit(c, name=name)
    return p


def test_what_is_in_a_box_is_the_block():
    p = _small([('entangle', [HAD(0), CNOT(0, 1)]), ('T on both', [T(0), T(1), CNOT(1, 0), T(0)]),
                ('undo', [CNOT(0, 1), HAD(0)])])
    for i, kind in enumerate(['normal form', 'U plus lollipops', 'normal form']):
        g, what = block_normal_form(p, 0, i)
        assert what == kind
        assert compare_tensors(g, p.block_graph(0, i, classical=False), preserve_scalar=False)
    g, _ = block_normal_form(p, 0, 1)
    pops = sorted(g.vdata(v, 'box_lollipop') for v in g.vertices() if g.vdata(v, 'box_lollipop') is not None)
    assert pops == list(range(1, len(pops) + 1)) and len(pops) >= 3
    assert all(g.type(v) in (VertexType.Z, VertexType.X) for v in g.vertices() if g.vdata(v, 'box_lollipop'))


def test_a_zero_block_is_drawn_as_it_is():
    # |0>, flipped, then post-selected on 0: the first block is zero, whatever comes in on qubit 1
    p = _small([('flip, post-select 0', [NOT(0), PostSelect(0, '0')]), ('H', [HAD(1)])], initial_states={0: '0'})
    g, what = block_normal_form(p, 0, 0)
    assert what == 'zero map'
    ax = draw_block_boxes(p, 0).axes[0]
    assert any('(zero map)' in t for t in _texts(ax))


def test_the_boxes_of_the_fold_transversal_hadamard_without_outcomes_are_their_blocks():
    p = _fold_h()
    for i in (1, 4):                                                 # transversal H, rotate 90°: 9 -> 9 unitaries
        g, what = block_normal_form(p, 0, i)
        assert what == 'normal form'
        assert compare_tensors(g, p.block_graph(0, i, classical=False), preserve_scalar=False)
