import numpy as np

__all__ = ['logsumexp']


def logsumexp(a, axis=None, keepdims=False):
    """log(sum(exp(a))) along ``axis``, computed stably, without scipy.

    Replaces ``scipy.special.logsumexp`` but is restricted to the
    ``(a, axis, keepdims)`` signature.

    """
    a = np.asarray(a)
    a_max = np.max(a, axis=axis, keepdims=True)
    # an all--inf slice gives a_max = -inf, and shifting by it would make inf-inf
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide='ignore'):
        out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True)) + a_max
    if not keepdims:
        out = np.squeeze(out, axis=axis) if axis is not None else out.reshape(())
    return out
