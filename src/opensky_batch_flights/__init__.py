from .resources import limit_threads

limit_threads()  # before numpy, numba and torch are imported by any module of this package
