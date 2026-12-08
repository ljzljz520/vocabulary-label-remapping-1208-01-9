"""地方音词表跨版本训练工具。

四核双训练席设计：BLAS 限单线程，并行度来自两个训练席进程，
每个训练席通过 CPU 亲和性绑定到两个核心。
"""
import os as _os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_var, "1")

__version__ = "0.1.0"
