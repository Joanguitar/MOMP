from typing import Literal

import numpy as np
import pytest

from MOMP.stop import General


@pytest.mark.parametrize("sign", (-1, 1))
@pytest.mark.parametrize("b_rel", (True, False))
@pytest.mark.parametrize("b_abs", (True, False))
@pytest.mark.parametrize("b_iter", (True, False))
@pytest.mark.parametrize("err_rel", (1, 1e-1, 1e-2))
@pytest.mark.parametrize("err_abs", (1, 1e-1, 1e-2))
@pytest.mark.parametrize("_iter", (1, 2, 3))
def test_General(
    _iter: int,
    err_abs: float,
    err_rel: float,
    b_iter: bool,
    b_abs: bool,
    b_rel: bool,
    sign: Literal[-1, 1],
):
    # Craft inputs that satisfy input parameters
    # (iterations, absolute error and relative error)
    Y = np.zeros((1, 1)) + err_abs / err_rel
    Y_res = np.zeros((1, 1)) + sign * err_abs
    AX_I = np.ones((1, _iter))

    # Compute if each condition should stop
    should_stop_iter = b_iter and (_iter >= 2)
    should_stop_abs = b_abs and (err_abs <= 0.1)
    should_stop_rel = b_rel and (err_rel <= 0.1)
    # Aggregate conditions
    should_stop = should_stop_iter or should_stop_abs or should_stop_rel

    # Instantiate
    stop = General(
        maxIter=2 if b_iter else None,
        minErr=0.1 if b_abs else None,
        minRelErr=0.1 if b_rel else None,
    )
    # Evaluate
    does_stop = stop(Y, Y_res, AX_I)
    assert does_stop == should_stop
