import numpy as np
import pytest
from scipy.linalg import hadamard

from MOMP.mp import MP, OMP, OMPmultiproj
from MOMP.proj import (
    MOMP_greedy_proj,
    MOMP_OMP_proj,
    MOMP_proj,
    OMP_proj,
    OMP_proj_FT,
    SMOMP_greedy_proj,
    SMOMP_proj,
)
from MOMP.stop import General

X_OMP = np.fft.fft(np.eye(6))
Y_OMP = X_OMP[:, 0]

A_MOMP = np.eye(6).reshape((6, 2, 3))
X_MOMP = [np.fft.fft(np.eye(2)), np.fft.fft(np.eye(3))]
Y_MOMP = np.fft.fft2([[1, 0, 0], [0, 0, 0]]).ravel()

A_SMOMP = [np.eye(2), np.eye(3)]
Y_SMOMP = Y_MOMP

A_SMOMP_2 = [np.eye(10).reshape((10, 2, 5)), np.eye(3)]
X_SMOMP_2 = [np.fft.fft(np.eye(2)), np.fft.fft(np.eye(5)), np.fft.fft(np.eye(3))]
__Y_fft = np.zeros(2 * 5 * 3)
__Y_fft[0] = 1
Y_SMOMP_2 = np.fft.fft(np.fft.fft2(__Y_fft.reshape((2, 5, 3))), axis=0).ravel()


OMPs = [
    OMP_proj(X_OMP),  # Classic OMP
    OMP_proj_FT(),  # Fast OMP with FT
]
MOMPs = [
    MOMP_greedy_proj(A_MOMP, X_MOMP),  # Greedy MOMP
    MOMP_greedy_proj(A_MOMP, X_MOMP, X_MOMP),  # Greedy MOMP + low_res
    MOMP_OMP_proj(A_MOMP, X_MOMP),  # MOMP running over OMP
    MOMP_proj(A_MOMP, X_MOMP),  # Classic MOMP
    MOMP_proj(A_MOMP, X_MOMP, sorting=np.arange(2)),  # Classic MOMP + sorting
    MOMP_proj(
        A_MOMP, X_MOMP, initial=MOMP_greedy_proj(A_MOMP, X_MOMP)
    ),  # Classic MOMP + initial
    # not normallized
    MOMP_greedy_proj(A_MOMP, X_MOMP, normallized=False),  # Greedy MOMP
    MOMP_greedy_proj(
        A_MOMP, X_MOMP, X_MOMP, normallized=False
    ),  # Greedy MOMP + low_res
    MOMP_OMP_proj(A_MOMP, X_MOMP, normallized=False),  # MOMP running over OMP
    MOMP_proj(A_MOMP, X_MOMP, normallized=False),  # Classic MOMP
    MOMP_proj(
        A_MOMP, X_MOMP, sorting=np.arange(2), normallized=False
    ),  # Classic MOMP + sorting
    MOMP_proj(
        A_MOMP,
        X_MOMP,
        initial=MOMP_greedy_proj(A_MOMP, X_MOMP),
        normallized=False,
    ),  # Classic MOMP + initial
]
SMOMPs = [
    SMOMP_greedy_proj(A_SMOMP, X_MOMP),  # Greedy SMOMP
    SMOMP_greedy_proj(A_SMOMP, X_MOMP, sorting=np.arange(2)),  # Greedy SMOMP + sorting
    SMOMP_greedy_proj(A_SMOMP, X_MOMP, X_MOMP),  # Greedy SMOMP + low_res
    SMOMP_greedy_proj([None] * 2, X_MOMP),  # Greedy SMOMP (pressumed A=I)
    SMOMP_greedy_proj(
        [None] * 2, X_MOMP, X_MOMP
    ),  # Greedy SMOMP (pressumed A=I) + low_res
    SMOMP_proj(A_SMOMP, X_MOMP),  # Classic SMOMP
    SMOMP_proj(A_SMOMP, X_MOMP, sorting=np.arange(2)),  # Classic SMOMP + sorting
    SMOMP_proj(A_SMOMP, X_MOMP, sorting=np.arange(2)),  # Classic SMOMP + sorting
    SMOMP_proj([None] * 2, X_MOMP),  # Classic SMOMP (pressumed A=I)
    SMOMP_proj(
        A_SMOMP, X_MOMP, initial=SMOMP_greedy_proj(A_SMOMP, X_MOMP)
    ),  # Classic SMOMP + initial
    # not normallized
    SMOMP_greedy_proj(A_SMOMP, X_MOMP, normallized=False),  # Greedy SMOMP
    SMOMP_greedy_proj(
        A_SMOMP, X_MOMP, sorting=np.arange(2), normallized=False
    ),  # Greedy SMOMP + sorting
    SMOMP_greedy_proj(
        A_SMOMP, X_MOMP, X_MOMP, normallized=False
    ),  # Greedy SMOMP + low_res
    SMOMP_greedy_proj(
        [None] * 2, X_MOMP, normallized=False
    ),  # Greedy SMOMP (pressumed A=I)
    SMOMP_greedy_proj(
        [None] * 2, X_MOMP, X_MOMP, normallized=False
    ),  # Greedy SMOMP (pressumed A=I) + low_res
    SMOMP_proj(A_SMOMP, X_MOMP, normallized=False),  # Classic SMOMP
    SMOMP_proj(
        A_SMOMP, X_MOMP, sorting=np.arange(2), normallized=False
    ),  # Classic SMOMP + sorting
    SMOMP_proj([None] * 2, X_MOMP, normallized=False),  # Classic SMOMP (pressumed A=I)
    SMOMP_proj(
        A_SMOMP,
        X_MOMP,
        initial=SMOMP_greedy_proj(A_SMOMP, X_MOMP),
        normallized=False,
    ),  # Classic SMOMP + initial
]
SMOMPs_2 = [
    SMOMP_greedy_proj(A_SMOMP_2, X_SMOMP_2),  # Greedy SMOMP
    SMOMP_greedy_proj(
        A_SMOMP_2, X_SMOMP_2, sorting=np.arange(3)
    ),  # Greedy SMOMP + sorting
    SMOMP_greedy_proj(A_SMOMP_2, X_SMOMP_2, X_SMOMP_2),  # Greedy SMOMP + low_res
    SMOMP_greedy_proj([None] * 3, X_SMOMP_2),  # Greedy SMOMP (pressumed A=I)
    SMOMP_greedy_proj(
        [None] * 3, X_SMOMP_2, X_SMOMP_2
    ),  # Greedy SMOMP (pressumed A=I) + low_res
    SMOMP_proj(A_SMOMP_2, X_SMOMP_2),  # Classic SMOMP
    SMOMP_proj(A_SMOMP_2, X_SMOMP_2, sorting=np.arange(3)),  # Classic SMOMP + sorting
    SMOMP_proj([None] * 3, X_SMOMP_2),  # Classic SMOMP (pressumed A=I)
    SMOMP_proj(
        A_SMOMP_2, X_SMOMP_2, initial=SMOMP_greedy_proj(A_SMOMP_2, X_SMOMP_2)
    ),  # Classic SMOMP + initial
]


@pytest.mark.parametrize("mp_class", (MP, OMP))
@pytest.mark.parametrize(
    "proj,Y",
    [(proj, Y_OMP) for proj in OMPs]
    + [(proj, Y_MOMP) for proj in MOMPs]
    + [(proj, Y_SMOMP) for proj in SMOMPs]
    + [(proj, Y_SMOMP_2) for proj in SMOMPs_2],
)
def test_mp(proj, Y, mp_class):
    # Flat test
    stop = General(maxIter=1)
    mp = mp_class(proj, stop)
    I, alpha = mp(Y)
    X = proj[I[0]]
    assert np.allclose(Y, X * alpha[0])
    # 1D test
    stop = General(maxIter=1)
    mp = mp_class(proj, stop)
    I, alpha = mp(Y[:, None])
    X = proj[I[0]]
    assert np.allclose(Y[:, None], X * alpha[0])


X_OMP_1 = np.fft.fft(np.eye(8))
X_OMP_2 = hadamard(8)


@pytest.mark.parametrize("flat", (True, False))
@pytest.mark.parametrize("ii_2", range(2, 4))
@pytest.mark.parametrize("ii_1", range(2, 4))
def test_multimp(ii_1: int, ii_2: int, flat: bool):
    Y = X_OMP_1[:, ii_1] + X_OMP_2[:, ii_2]
    if not flat:
        Y = Y[:, None]
    stop = General(maxIter=2)
    mp = OMPmultiproj([OMP_proj(X_OMP_1), OMP_proj(X_OMP_2)], stop)
    print(X_OMP_2)
    Ind, I, alpha = mp(Y)
    # Perfect index match
    ind, ii = Ind[0], I[0]
    match ind:
        case 0:
            assert ii == ii_1
        case 1:
            assert ii == ii_2
        case _:
            raise ValueError("ind must be 0 or 1")
    # Reconstruction
    Y_pred = np.zeros_like(Y)
    print(alpha)
    for ind, ii, a in zip(Ind, I, alpha):
        if flat:
            Y_pred += mp.projs[ind][ii] * a
        else:
            Y_pred += mp.projs[ind][ii][..., None] * a
    assert np.allclose(Y, Y_pred)
