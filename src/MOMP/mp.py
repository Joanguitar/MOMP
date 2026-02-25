from abc import ABC, abstractmethod
from typing import Any, Generic

import numpy as np

from MOMP.proj import ProjAbstract
from MOMP.stop import StopAbstract
from MOMP.typing import DType, ShapeType, YType


class MatchingPursuitAbstract(ABC, Generic[ShapeType, DType]):
    @abstractmethod
    def __call__(
        self, Y: YType[ShapeType, DType]
    ) -> tuple[np.ndarray[tuple[int, ...], DType], np.ndarray[tuple[int], Any]]: ...


class MP(MatchingPursuitAbstract[ShapeType, DType]):
    def __init__(
        self, proj: ProjAbstract[ShapeType, DType], stop: StopAbstract[ShapeType, DType]
    ):
        self.proj = proj
        self.stop = stop

    def __call__(
        self, Y: YType[ShapeType, DType]
    ) -> tuple[np.ndarray[tuple[int, ...], Any], np.ndarray[tuple[int, ...], DType]]:
        bool_flat = len(Y.shape) == 1  # Check if Y is a vector
        if bool_flat:
            Y = Y[..., np.newaxis]
        # Initialization
        I = []
        AX_I = np.zeros((Y.shape[0], 0))
        alpha = np.zeros((0, Y.shape[1]))
        Y_res = Y.copy()
        # Loop
        while not self.stop(Y, Y_res, AX_I, alpha):
            ii = self.proj(Y_res)
            AX_ii = self.proj[ii]
            I.append(ii)
            AX_I = np.concatenate([AX_I, AX_ii[:, np.newaxis]], axis=1)
            alpha_ii = np.linalg.lstsq(AX_ii[:, np.newaxis], Y_res, rcond=None)[0]
            alpha = np.concatenate([alpha, alpha_ii], axis=0)
            Y_res -= AX_ii[:, np.newaxis] * alpha_ii
        # Undo flatness
        if bool_flat:
            alpha = alpha[:, 0]
        return np.array(I), alpha


class OMP(MatchingPursuitAbstract[ShapeType, DType]):
    def __init__(
        self, proj: ProjAbstract[ShapeType, DType], stop: StopAbstract[ShapeType, DType]
    ):
        self.proj = proj
        self.stop = stop

    def __call__(
        self, Y: YType[ShapeType, DType]
    ) -> tuple[np.ndarray[tuple[int, ...], Any], np.ndarray[tuple[int, ...], DType]]:
        bool_flat = len(Y.shape) == 1  # Check if Y is a vector
        if bool_flat:
            Y = Y[..., np.newaxis]
        # Initialization
        I = []
        AX_I = np.zeros((Y.shape[0], 0))
        alpha = np.zeros((0, Y.shape[1]))
        Y_res = Y.copy()
        # Loop
        while not self.stop(Y, Y_res, AX_I, alpha):
            ii = self.proj(Y_res)
            AX_ii = self.proj[ii]
            I.append(ii)
            AX_I = np.concatenate([AX_I, AX_ii[:, np.newaxis]], axis=1)
            alpha = np.linalg.lstsq(AX_I, Y, rcond=None)[0]
            Y_res = Y - np.dot(AX_I, alpha)
        # Undo flatness
        if bool_flat:
            alpha = alpha[:, 0]
        return np.array(I), alpha


class OMPmultiproj(MatchingPursuitAbstract[ShapeType, DType]):
    def __init__(
        self,
        projs: list[ProjAbstract[ShapeType, DType]],
        stop: StopAbstract[ShapeType, DType],
    ):
        self.projs = projs
        self.stop = stop

    def __call__(self, Y: YType[ShapeType, DType]) -> tuple[
        np.ndarray[tuple[int], Any],
        np.ndarray[tuple[int, ...], Any],
        np.ndarray[tuple[int, ...], DType],
    ]:
        bool_flat = len(Y.shape) == 1  # Check if Y is a vector
        if bool_flat:
            Y = Y[..., np.newaxis]
        # Initialization
        I_p = []
        I = []
        AX_I = np.zeros((Y.shape[0], 0))
        alpha = np.zeros((0, Y.shape[1]))
        Y_res = Y.copy()
        # Loop
        while not self.stop(Y, Y_res, AX_I, alpha):
            proj_best = -1
            ii_p = -1
            for ii_proj, proj in enumerate(self.projs):
                ii_c = proj(Y_res)
                AX_ii_c = proj[ii_c]
                proj_c = np.linalg.norm(
                    np.dot(AX_ii_c.conj(), Y_res), ord=2
                ) / np.linalg.norm(AX_ii_c, ord=2)
                if proj_c > proj_best:
                    ii_p = ii_proj
                    ii = ii_c
                    AX_ii = AX_ii_c
                    proj_best = proj_c
            I_p.append(ii_p)
            I.append(ii)
            AX_I = np.concatenate([AX_I, AX_ii[:, np.newaxis]], axis=1)
            alpha = np.linalg.lstsq(AX_I, Y, rcond=None)[0]
            Y_res = Y - np.dot(AX_I, alpha)
        # Undo flatness
        if bool_flat:
            alpha = alpha[:, 0]
        return np.asarray(I_p), I, alpha
