from typing import Any, TypeAlias, TypeVar

import numpy as np

ShapeType = TypeVar("ShapeType", bound=tuple[int, ...])
DType = TypeVar("DType", bound=np.dtype[Any])

arrType: TypeAlias = np.ndarray[tuple[int], DType]
matType: TypeAlias = np.ndarray[tuple[int, int], DType]
tenType: TypeAlias = np.ndarray[tuple[int, ...], DType]
YType: TypeAlias = np.ndarray[ShapeType, DType]
AX_IType: TypeAlias = np.ndarray[ShapeType, np.integer]
