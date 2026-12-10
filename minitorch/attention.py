"""
minitorch.attention
===================

Scaled dot-product attention, built from two modules: MatMul (a product of two arrays) and Softmax, and the
sinusoidal positional encodings. A sequence of T vectors of size d is stored one vector per row, as an array of
shape (T, d), and a batch of N sequences has shape (N, T, d). Every module here accepts any number of leading
dimensions, as NumPy's @ does.
"""

import numpy as np

from .module import Module


def causal_mask(T):
    """Boolean array of shape (T, T), True where query i may attend to key j, that is where j <= i (provided)."""
    return np.tril(np.ones((T, T), dtype=bool))


class Softmax(Module):
    """Softmax over the last axis (provided).

    For one row, a = softmax(z) has the Jacobian da_i / dz_j = a_i (delta_ij - a_j). Given the gradient grad
    with respect to a, the gradient with respect to z is therefore a * (grad - sum_j a_j grad_j).
    """

    def __init__(self):
        self.cache = None

    def forward(self, z):
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        self.cache = e / e.sum(axis=-1, keepdims=True)
        return self.cache

    def backward(self, grad):
        a = self.cache
        return a * (grad - (grad * a).sum(axis=-1, keepdims=True))


class MatMul(Module):
    """Matrix product C = A @ B of two arrays of shapes (..., n, k) and (..., k, m).

    MatMul has no parameters, but two inputs: its backward returns the gradients with respect to both.
    """

    def __init__(self):
        self.cache = None

    def forward(self, A, B):
        """Returns A @ B, of shape (..., n, m). Saves what backward needs in self.cache."""
        self.cache = (A, B)
        return A @ B

    def backward(self, grad):
        """grad has shape (..., n, m). Returns the pair (dA, dB), with the shapes of A and B."""
        A, B = self.cache
        return grad @ np.swapaxes(B, -1, -2), np.swapaxes(A, -1, -2) @ grad


class Attention(Module):
    """Scaled dot-product attention: output = softmax(Q @ K.T / sqrt(d)) @ V, the softmax over each row.

    Q has shape (..., T_q, d), K shape (..., T_k, d) and V shape (..., T_k, d_v); the output has shape
    (..., T_q, d_v). With causal=True, query i may only attend to keys j <= i (this needs T_q = T_k).
    Attention has no parameters.
    """

    def __init__(self, causal=False):
        self.causal = causal
        self.scores_matmul = MatMul()           # Q @ K.T
        self.softmax = Softmax()
        self.output_matmul = MatMul()           # weights @ V
        self.weights = None                     # the attention weights, read by the plots
        self.cache = None

    def forward(self, Q, K, V):
        """Returns the output, of shape (..., T_q, d_v), and keeps the attention weights in self.weights.

        Saves the scale 1 / sqrt(d) in self.cache: the three modules save the rest.
        """
        self.cache = 1 / np.sqrt(Q.shape[-1])
        scores = self.scores_matmul(Q, np.swapaxes(K, -1, -2)) * self.cache
        if self.causal:
            scores = np.where(causal_mask(scores.shape[-1]), scores, -1e9)
        self.weights = self.softmax(scores)
        return self.output_matmul(self.weights, V)

    def backward(self, grad):
        """grad has shape (..., T_q, d_v). Returns (dQ, dK, dV)."""
        dweights, dV = self.output_matmul.backward(grad)
        dQ, dK_T = self.scores_matmul.backward(self.softmax.backward(dweights) * self.cache)
        return dQ, np.swapaxes(dK_T, -1, -2), dV


def positional_encoding(n, d):
    """Sinusoidal positional encodings: an array of shape (n, d), whose row p encodes position p.

    For m = 0, ..., d/2 - 1, with omega_m = 10000 ** (-2m / d), column 2m holds sin(omega_m * p) and
    column 2m + 1 holds cos(omega_m * p). d is even.
    """
    p = np.arange(n)[:, None]
    omega = 10000.0 ** (-2 * np.arange(d // 2) / d)
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(p * omega)
    pe[:, 1::2] = np.cos(p * omega)
    return pe
