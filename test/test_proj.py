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
    compute_X_ii,
    lr2hr,
    lr2hr_S,
)

X_OMP = np.fft.fft(np.eye(6))
Y_OMP = X_OMP[:, 0]

A_MOMP = np.eye(2 * 5 * 3).reshape((2 * 5 * 3, 2, 5, 3))
X_MOMP = [np.fft.fft(np.eye(2)), np.fft.fft(np.eye(5)), np.fft.fft(np.eye(3))]
Y_MOMP = np.ones(2 * 5 * 3)

A_SMOMP = [np.eye(2), np.eye(5), np.eye(3)]
Y_SMOMP = Y_MOMP

A_SMOMP_2 = [np.eye(10).reshape((10, 2, 5)), np.eye(3)]
X_SMOMP_2 = [np.fft.fft(np.eye(2)), np.fft.fft(np.eye(5)), np.fft.fft(np.eye(3))]
Y_SMOMP_2 = np.ones(2 * 5 * 3)


OMPs = [
    OMP_proj(X_OMP),  # Classic OMP
    OMP_proj_FT(),  # Fast OMP with FT
]
MOMPs = [
    MOMP_greedy_proj(A_MOMP, X_MOMP),  # Greedy MOMP
    MOMP_greedy_proj(A_MOMP, X_MOMP, X_MOMP),  # Greedy MOMP + low_res
    MOMP_OMP_proj(A_MOMP, X_MOMP),  # MOMP running over OMP
    MOMP_proj(A_MOMP, X_MOMP),  # Classic MOMP
    MOMP_proj(A_MOMP, X_MOMP, sorting=np.arange(3)),  # Classic MOMP + sorting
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
        A_MOMP, X_MOMP, sorting=np.arange(3), normallized=False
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
    SMOMP_greedy_proj(A_SMOMP, X_MOMP, sorting=np.arange(3)),  # Greedy SMOMP + sorting
    SMOMP_greedy_proj(A_SMOMP, X_MOMP, X_MOMP),  # Greedy SMOMP + low_res
    SMOMP_greedy_proj([None] * 3, X_MOMP),  # Greedy SMOMP (pressumed A=I)
    SMOMP_greedy_proj(
        [None] * 3, X_MOMP, X_MOMP
    ),  # Greedy SMOMP (pressumed A=I) + low_res
    SMOMP_proj(A_SMOMP, X_MOMP),  # Classic SMOMP
    SMOMP_proj(A_SMOMP, X_MOMP, sorting=np.arange(3)),  # Classic SMOMP + sorting
    SMOMP_proj(A_SMOMP, X_MOMP, sorting=np.arange(3)),  # Classic SMOMP + sorting
    SMOMP_proj([None] * 3, X_MOMP),  # Classic SMOMP (pressumed A=I)
    SMOMP_proj(
        A_SMOMP, X_MOMP, initial=SMOMP_greedy_proj(A_SMOMP, X_MOMP)
    ),  # Classic SMOMP + initial
    # not normallized
    SMOMP_greedy_proj(A_SMOMP, X_MOMP, normallized=False),  # Greedy SMOMP
    SMOMP_greedy_proj(
        A_SMOMP, X_MOMP, sorting=np.arange(3), normallized=False
    ),  # Greedy SMOMP + sorting
    SMOMP_greedy_proj(
        A_SMOMP, X_MOMP, X_MOMP, normallized=False
    ),  # Greedy SMOMP + low_res
    SMOMP_greedy_proj(
        [None] * 3, X_MOMP, normallized=False
    ),  # Greedy SMOMP (pressumed A=I)
    SMOMP_greedy_proj(
        [None] * 3, X_MOMP, X_MOMP, normallized=False
    ),  # Greedy SMOMP (pressumed A=I) + low_res
    SMOMP_proj(A_SMOMP, X_MOMP, normallized=False),  # Classic SMOMP
    SMOMP_proj(
        A_SMOMP, X_MOMP, sorting=np.arange(3), normallized=False
    ),  # Classic SMOMP + sorting
    SMOMP_proj([None] * 3, X_MOMP, normallized=False),  # Classic SMOMP (pressumed A=I)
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


@pytest.mark.parametrize(
    "proj,Y",
    [(proj, Y_OMP) for proj in OMPs]
    + [(proj, Y_MOMP) for proj in MOMPs]
    + [(proj, Y_SMOMP) for proj in SMOMPs]
    + [(proj, Y_SMOMP_2) for proj in SMOMPs_2],
)
def test_proj(proj, Y):
    xx_1, xx_2 = [proj[proj(Y[..., None])] for _ in range(2)]
    np.testing.assert_array_almost_equal(xx_1, xx_2)
    for xx in (xx_1, xx_2):
        cos = np.dot(Y.conj(), xx) / np.linalg.norm(Y) / np.linalg.norm(xx)
        assert np.abs(cos) > 0.95, f"cos={cos}, xx={xx}, Y={Y}"


@pytest.mark.parametrize("normallized", (False, True))
@pytest.mark.parametrize("ii_3", range(2))
@pytest.mark.parametrize("ii_2", range(2))
@pytest.mark.parametrize("ii_1", range(2))
def test_lr2hr(ii_1, ii_2, ii_3, normallized):
    ii = [ii_1, ii_2, ii_3]
    Y = compute_X_ii([X[:, iii] for X, iii in zip(X_MOMP, ii)]).ravel()[:, None]
    # test identity
    print(Y)
    ii_hr = lr2hr(ii, Y, A_MOMP, X_MOMP, X_MOMP, normallized=normallized)
    assert len(ii_hr) == len(ii)
    for ii_hr_i, ii_i in zip(ii_hr, ii):
        assert ii_hr_i == ii_i


@pytest.mark.parametrize("normallized", (False, True))
@pytest.mark.parametrize("A", ([None] * 3, A_SMOMP))
@pytest.mark.parametrize("ii_3", range(2))
@pytest.mark.parametrize("ii_2", range(2))
@pytest.mark.parametrize("ii_1", range(2))
def test_lr2hr_S(ii_1, ii_2, ii_3, A, normallized):
    ii = [ii_1, ii_2, ii_3]
    Y = compute_X_ii([X[:, iii] for X, iii in zip(X_MOMP, ii)])
    if A[0] is None:
        Y = Y.reshape([-1] + [X.shape[0] for X in X_MOMP])
    else:
        Y = Y.reshape([-1] + [aa.shape[0] for aa in A])
    # test identity
    ii_hr = lr2hr_S(ii, Y, A, X_MOMP, X_MOMP, normallized=normallized)
    assert len(ii_hr) == len(ii)
    for ii_hr_i, ii_i in zip(ii_hr, ii):
        assert ii_hr_i == ii_i
