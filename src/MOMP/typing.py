from typing import TypeAlias, TypeVar

import numpy as np

YType = TypeVar("YType", bound=np.ndarray)
AX_IType: TypeAlias = np.ndarray[tuple[int, ...], np.integer]
