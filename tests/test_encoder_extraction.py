import pytest
from pyzx.symbolic import new_var

from zxqec.codes.encoder_extraction import (
    boolean_bialgebra_phase,
    generalized_bialgebra_phases,
)


def test_generalized_bialgebra_copies_boolean_phases_and_tracks_scalar():
    left = new_var('left', True)
    right = new_var('right', True)

    left_copies, right_copies, scalar_phase = generalized_bialgebra_phases(
        left, right
    )

    assert left_copies == (left, left)
    assert right_copies == (right, right)
    assert scalar_phase.terms == (left * right).terms
    assert boolean_bialgebra_phase(left, left).terms == left.terms


def test_generalized_bialgebra_rejects_non_boolean_phases():
    with pytest.raises(ValueError, match='must be Boolean'):
        boolean_bialgebra_phase(new_var('angle', False), new_var('bit', True))
