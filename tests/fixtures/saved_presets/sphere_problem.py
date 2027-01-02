import numpy as np

from saealib import Problem

problem = Problem(
    lambda x: float(np.sum(np.asarray(x, dtype=float) ** 2)),
    dim=3,
    n_obj=1,
    direction=np.array([-1.0]),
    lb=[-5.0] * 3,
    ub=[5.0] * 3,
)
