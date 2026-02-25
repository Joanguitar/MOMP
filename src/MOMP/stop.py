from abc import ABC, abstractmethod
from typing import Generic

import numpy as np

from MOMP.typing import DType, ShapeType, YType


class StopAbstract(ABC, Generic[ShapeType, DType]):
    @abstractmethod
    def __call__(
        self,
        Y: YType[ShapeType, DType],
        Y_res: YType[ShapeType, DType],
        AX_I: np.ndarray[tuple[int, ...], int],
        *args,
        **kwargs
    ): ...


class General(StopAbstract):
    def __init__(
        self,
        maxIter: None | int = None,
        minErr: None | float = None,
        minRelErr: None | float = None,
    ):
        self.maxIter = maxIter
        self.minErr = minErr
        self.minRelErr = minRelErr

    def __call__(
        self,
        Y: YType[ShapeType, DType],
        Y_res: YType[ShapeType, DType],
        AX_I: np.ndarray[ShapeType, int],
        *args,
        **kwargs
    ):
        if self.maxIter is not None and AX_I.shape[-1] >= self.maxIter:
            return True
        Y_res_norm = np.linalg.norm(Y_res) / np.sqrt(Y_res.shape[-1])
        if self.minErr is not None and Y_res_norm <= self.minErr:
            return True
        Y_norm = np.linalg.norm(Y) / np.sqrt(Y.shape[-1])
        if self.minRelErr is not None and Y_res_norm <= self.minRelErr * Y_norm:
            return True
        return False
