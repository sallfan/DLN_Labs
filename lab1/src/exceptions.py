class EigenvalueError(Exception):
    pass


class InvalidMatrixError(EigenvalueError):
    pass


class InvalidAccuracyError(EigenvalueError):
    pass


class ConvergenceError(EigenvalueError):
    pass


class NumericalError(EigenvalueError):
    pass
