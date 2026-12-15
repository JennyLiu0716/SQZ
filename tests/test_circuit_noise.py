"""Circuit-level noise of a Stim file (gates, waiting qubits, resets, measurement results) as faults of error_formulas.

Checked against three things that do not come from zxqec: the noise lines of Gidney, Shutty and Jones's own d = 5
file, Stim's detector error model (with S for T, which Stim can run), and the exact numbers of Wan and Zapirain,
"Exact logical error rates for magic state cultivation", arXiv:2609.18922 (Appendix A, Tables 7 and 8)."""
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import pytest

from zxqec.qprogram import circuit_noise, error_formulas, parse_stim, program_from_stim, uniform_noise

CULTIVATION = Path(__file__).parent.parent / 'examples' / 'circuits' / 'cultivation'


def _noise_of(text, **kw):
    program, circuit = program_from_stim(text)
    return circuit_noise(error_formulas(program, **kw), circuit), circuit


@pytest.fixture(scope='module')
def unitary_d3():
    return _noise_of((CULTIVATION / 'd3_cultivation_unitary.stim').read_text())[0]


def test_uniform_noise_gives_gidneys_noise_back():
    stim = pytest.importorskip('stim')
    published = str(stim.Circuit((CULTIVATION / 'd5_cultivation_gidney_s.stim').read_text()).flattened())
    published = published.split('\nMPP')[0]                        # the noiseless final check
    lines = [re.sub(r'^(MX?)\([\d.]+\)', r'\1', line) for line in published.splitlines()
             if not re.match(r'(DEPOLARIZE|X_ERROR|Z_ERROR)', line)]

    def steps(text):                                                # per time step, the operations and noise per target
        out = [Counter()]
        for line in text.splitlines():
            name, *targets = line.split()
            if name == 'TICK':
                out.append(Counter())
            elif not re.match(r'DETECTOR|OBSERVABLE|SHIFT|QUBIT', name):
                width = 2 if name.startswith(('CX', 'DEPOLARIZE2')) else 1
                out[-1].update((name, *targets[i:i + width]) for i in range(0, len(targets), width))
        return out

    assert steps(uniform_noise('\n'.join(lines), 0.001)) == steps(published)


def test_the_locations_of_d5_cultivation_are_those_published():
    noise, _ = _noise_of((CULTIVATION / 'd5_cultivation.stim').read_text())
    assert len(noise.locations) == 3564 and sum(not loc.faults for loc in noise.locations) == 1568
    assert noise.counts() == {'gate': (530, 7314, 0), 'idle': (2823, 8469, 1568), 'reset': (118, 118, 0),
                              'measurement': (93, 93, 0)}
    assert all(loc.p == 0.001 for loc in noise.locations)
    # every fault is one fault after one gate, so k faults here do what at most k faults after gates do
    gate_faults = {frozenset(e.items()) for _place, kinds in noise.formulas.single_faults() for e in kinds}
    assert all(frozenset(e.items()) in gate_faults for loc in noise.locations for e in loc.faults)


def test_the_same_detectors_as_stim_with_the_same_probabilities():
    stim = pytest.importorskip('stim')
    p = 1e-6
    text = uniform_noise((CULTIVATION / 'd3_cultivation.stim').read_text(), p)
    text = re.sub(r'(?m)^T(_DAG)? ', lambda m: 'S{} '.format(m.group(1) or ''), text)
    theirs: dict = defaultdict(float)
    for e in stim.Circuit(text).detector_error_model().flattened():
        if e.type == 'error':
            theirs[frozenset(t.val for t in e.targets_copy() if t.is_relative_detector_id())] += e.args_copy()[0]
    noise, circuit = _noise_of(text, final_check=False)
    assert len(noise.locations) == 629
    ours: dict = defaultdict(float)
    for loc in noise.locations:
        for e in loc.faults:
            flipped = noise.formulas.signature(e)[0]
            ours[frozenset(i for i, d in enumerate(circuit.detectors) if len(flipped & set(d)) % 2)] += p / len(loc.letters)
    theirs.pop(frozenset(), None), ours.pop(frozenset(), None)
    assert set(ours) == set(theirs) and len(ours) == 315
    assert all(math.isclose(ours[k], theirs[k], rel_tol=1e-3) for k in ours)


def test_the_published_exact_numbers_at_d3(unitary_d3):
    assert len(unitary_d3.locations) == 518 and sum(not loc.faults for loc in unitary_d3.locations) == 116
    assert unitary_d3.series(1) == [(1, 0), (Fraction(77, 3), 0)]
    weight, wrong = unitary_d3.lowest_wrong(2)                       # about 45 s: every pair of faults
    assert weight == 2 and len(wrong) == 12 and sum(map(len, wrong.values())) == 96
    ef = unitary_d3.formulas
    second = sum(Fraction(ef.logical_error(unitary_d3.pattern(s))).limit_denominator(64)
                 * math.prod(Fraction(1, len(unitary_d3.locations[i].letters)) for i, _j in s)
                 for sets in wrong.values() for s in sets)
    assert second == Fraction(32, 75)
    one = next(iter(wrong.values()))[0]
    assert ef.classify_directly(unitary_d3.pattern(one)) == 'wrong' and 'on qubit' in unitary_d3.explain(one)
    x = 0.001 / 0.999
    leading = 0.999 ** 402 * float(second) * x ** 2
    assert unitary_d3.probability(wrong, 'logical error') == pytest.approx(leading)
    assert unitary_d3.probability(wrong, 'wrong') == pytest.approx(leading * (176 / 225) / (32 / 75))


def test_a_small_circuit_by_hand():
    # the parity of two qubits, read twice by a helper that is reset in between
    text = uniform_noise('R 0 1 2\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2\nTICK\nR 2\nTICK\nCX 0 2\nTICK\nCX 1 2\nTICK\nM 2\n',
                         0.01)
    noise, _ = _noise_of(text, final_check=False)
    assert noise.counts() == {'gate': (4, 60, 0), 'idle': (12, 36, 2), 'reset': (4, 4, 0), 'measurement': (2, 2, 0)}
    flip = next(loc for loc in noise.locations if loc.kind == 'measurement')
    assert noise.formulas.signature(flip.faults[0])[0] == {'c[0]'}              # this result and nothing else
    assert str(flip) == 'measurement on qubit 2 (M 2, p = 0.01)'
    wait = next(loc for loc in noise.locations if loc.kind == 'idle' and loc.qubits == (1,))      # during CX 0 2
    assert noise.formulas.signature(wait.faults[0]) == ({'c[0]', 'c[1]'}, set(), {'ox1'})         # X: both results
    assert noise.no_fault() == pytest.approx(0.99 ** 20)                        # 22 locations, 2 without effect
    assert noise.probability([()]) == pytest.approx(0.99 ** 20)
    counts = noise.sample(500, seed=1)
    assert sum(counts.values()) == 500 and 0 < counts['caught'] < 500
    assert noise.series(0) == [(1, 0)]


def test_the_fidelity_of_a_wrong_state():
    program, _ = program_from_stim('RX 0\nT 0\n')
    ef = error_formulas(program, final_check=False)
    k = ef.places[-1].index                                         # right after the T
    for letter, error in (('X', 0.5), ('Y', 0.5), ('Z', 1.0)):
        assert ef.outcomes({k: letter})['wrong'] == pytest.approx(1.0)
        assert ef.logical_error({k: letter}) == pytest.approx(error)
    assert ef.logical_error({}) == 0.0


def test_the_logical_error_needs_a_pure_state():
    # qubit 0 is copied onto qubit 1, which is then thrown away by a reset: qubit 0 is 0 or 1, not equally likely
    program, _ = program_from_stim('RX 0\nT 0\nH 0\nR 1\nCX 0 1\nR 1\n')
    ef = error_formulas(program, final_check=False)
    k = next(pl.index for pl in ef.places if pl.name == 'CNOT' and pl.qubit == 0)
    assert ef.outcomes({k: 'X'}) == pytest.approx({'caught': 0.0, 'harmless': 0.0, 'wrong': 1.0})
    with pytest.raises(NotImplementedError, match='mixed state'):
        ef.logical_error({k: 'X'})


def test_what_is_refused():
    plain = 'R 0 1\nTICK\nCX 0 1\nTICK\nM 1\n'
    program, circuit = program_from_stim(plain)
    ef = error_formulas(program, final_check=False)
    with pytest.raises(ValueError, match='no noise lines'):
        circuit_noise(ef, circuit)
    with pytest.raises(ValueError, match='noise already'):
        uniform_noise(uniform_noise(plain, 0.1), 0.1)
    with pytest.raises(ValueError, match="not those of this circuit"):
        circuit_noise(ef, uniform_noise('R 0 1\nTICK\nCX 1 0\nTICK\nM 1\n', 0.1))
    with pytest.raises(ValueError, match='stages without faults'):
        circuit_noise(error_formulas(program, final_check=False, stages=[]), uniform_noise(plain, 0.1))
    with pytest.raises(NotImplementedError, match='PAULI_CHANNEL_1'):
        circuit_noise(ef, parse_stim('R 0 1\nPAULI_CHANNEL_1(0.1,0.1,0.1) 0\nCX 0 1\nM 1\n'))
    with pytest.raises(ValueError, match='max_faults'):
        circuit_noise(ef, uniform_noise(plain, 0.1)).series(3)
