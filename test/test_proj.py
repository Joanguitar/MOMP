import numpy as np
import pytest

from MOMP.proj import (
    MOMP_greedy_proj,
    MOMP_OMP_proj,
    MOMP_proj,
    OMP_proj,
    OMP_proj_FT,
    SMOMP_greedy_proj,
    SMOMP_proj,
)

X_OMP = np.fft.fft(np.eye(6))
Y_OMP = X_OMP[:, 0]

A_MOMP = np.eye(6).reshape((6, 2, 3))
X_MOMP = [np.fft.fft(np.eye(2)), np.fft.fft(np.eye(3))]
Y_MOMP = np.fft.fft2([[1, 0, 0], [0, 0, 0]]).ravel()

A_SMOMP = [np.eye(2), np.eye(3)]
Y_SMOMP = Y_MOMP


@pytest.mark.parametrize(
    "proj,Y",
    [
        (OMP_proj(X_OMP), Y_OMP),  # Classic OMP
        (OMP_proj_FT(), Y_OMP),  # Fast OMP with FT
        (MOMP_OMP_proj(A_MOMP, X_MOMP), Y_MOMP),  # MOMP running over OMP
        (MOMP_proj(A_MOMP, X_MOMP), Y_MOMP),  # Classic MOMP
        (SMOMP_proj(A_SMOMP, X_MOMP), Y_SMOMP),  # Classic SMOMP
        (SMOMP_greedy_proj(A_SMOMP, X_MOMP), Y_SMOMP),  # Greedy SMOMP
        (MOMP_greedy_proj(A_MOMP, X_MOMP), Y_OMP),  # Greedy MOMP
    ],
)
def test_proj(proj, Y):
    _, xx = proj(Y[..., None])
    cos = np.dot(Y.conj(), xx) / np.linalg.norm(Y) / np.linalg.norm(xx)
    assert np.abs(cos) > 0.9
