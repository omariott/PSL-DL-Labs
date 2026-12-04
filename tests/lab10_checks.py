"""Checks for the functions written inside the Lab 10 notebook.

pytest cannot see functions defined in notebook cells, so each check takes the student's
functions as arguments. The notebook calls them, for example:

    checks.matmul_forward(matmul_forward)

A check raises an AssertionError that says what is wrong, and prints a line when everything passes.
The functions are named check-style, not test_*, so pytest does not collect them.
"""

import numpy as np

from minitorch.utils import numerical_gradient

ATOL = 1e-6


def _softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _pair(result, name, first, second):
    assert isinstance(result, tuple) and len(result) == 2, f"{name} must return ({first}, {second})"
    return result


def _array(value, shape, name):
    assert value is not None, f"{name} returned None"
    value = np.asarray(value)
    assert value.shape == tuple(shape), f"{name} has shape {value.shape}, expected {tuple(shape)}"
    return value


def _match(analytic, numerical, name):
    assert np.allclose(analytic, numerical, atol=ATOL), (
        f"{name} does not match the numerical gradient "
        f"(largest difference {np.abs(analytic - numerical).max():.2e})"
    )


def _inputs(rng, batched):
    lead = (2,) if batched else ()
    Q = rng.normal(size=lead + (3, 4))
    K = rng.normal(size=lead + (5, 4))
    V = rng.normal(size=lead + (5, 2))
    return Q, K, V


def matmul_forward(matmul_forward):
    rng = np.random.default_rng(0)
    for shape_a, shape_b in [((3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5))]:
        A, B = rng.normal(size=shape_a), rng.normal(size=shape_b)
        C, _ = _pair(matmul_forward(A, B), "matmul_forward", "C", "cache")
        C = _array(C, (A @ B).shape, "matmul_forward output")
        assert np.allclose(C, A @ B), f"matmul_forward: wrong values for inputs of shapes {shape_a} and {shape_b}"
    print("matmul_forward: all checks passed")


def attention_forward(attention_forward):
    rng = np.random.default_rng(1)
    for batched in (False, True):
        Q, K, V = _inputs(rng, batched)
        result = attention_forward(Q, K, V)
        assert isinstance(result, tuple) and len(result) == 3, "attention_forward must return (out, weights, cache)"
        out, weights, _ = result
        expected_weights = _softmax(Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1]))
        weights = _array(weights, expected_weights.shape, "attention_forward weights")
        assert np.allclose(weights.sum(axis=-1), 1), "attention_forward: every row of weights must sum to 1"
        assert np.allclose(weights, expected_weights), \
            "attention_forward: wrong weights (did you divide the scores by sqrt(d)?)"
        out = _array(out, (expected_weights @ V).shape, "attention_forward output")
        assert np.allclose(out, expected_weights @ V), "attention_forward: wrong output"

    X = rng.normal(size=(5, 4))
    out, weights, _ = attention_forward(X, X, X, causal=True)
    weights = _array(weights, (5, 5), "attention_forward weights with causal=True")
    assert np.allclose(np.triu(weights, k=1), 0), \
        "attention_forward with causal=True: query i must give a weight of 0 to every key j > i"
    assert np.allclose(weights.sum(axis=-1), 1), \
        "attention_forward with causal=True: every row of weights must still sum to 1 (mask the scores)"
    scores = np.where(np.tril(np.ones((5, 5), dtype=bool)), X @ X.T / 2, -np.inf)
    assert np.allclose(weights, _softmax(scores)), "attention_forward with causal=True: wrong weights"
    print("attention_forward: all checks passed")


def positional_encoding(positional_encoding):
    pe = _array(positional_encoding(50, 16), (50, 16), "positional_encoding(50, 16)")
    p = np.arange(50)[:, None]
    omega = 10000.0 ** (-2 * np.arange(8) / 16)
    assert np.allclose(pe[:, 0::2], np.sin(p * omega)), "positional_encoding: wrong values in the even columns"
    assert np.allclose(pe[:, 1::2], np.cos(p * omega)), "positional_encoding: wrong values in the odd columns"
    print("positional_encoding: all checks passed")


def matmul_backward(matmul_forward, matmul_backward):
    rng = np.random.default_rng(2)
    for shape_a, shape_b in [((3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5))]:
        A, B = rng.normal(size=shape_a), rng.normal(size=shape_b)
        g = rng.normal(size=(A @ B).shape)
        _, cache = matmul_forward(A, B)
        dA, dB = _pair(matmul_backward(g, cache), "matmul_backward", "dA", "dB")
        dA = _array(dA, A.shape, "matmul_backward dA")
        dB = _array(dB, B.shape, "matmul_backward dB")
        _match(dA, numerical_gradient(lambda a: np.sum(matmul_forward(a, B)[0] * g), A), "matmul_backward dA")
        _match(dB, numerical_gradient(lambda b: np.sum(matmul_forward(A, b)[0] * g), B), "matmul_backward dB")
    print("matmul_backward: all checks passed")


def attention_backward(attention_forward, attention_backward):
    rng = np.random.default_rng(3)
    for batched in (False, True):
        Q, K, V = _inputs(rng, batched)
        out, _, cache = attention_forward(Q, K, V)
        g = rng.normal(size=np.shape(out))
        result = attention_backward(g, cache)
        assert isinstance(result, tuple) and len(result) == 3, "attention_backward must return (dQ, dK, dV)"
        dQ = _array(result[0], Q.shape, "attention_backward dQ")
        dK = _array(result[1], K.shape, "attention_backward dK")
        dV = _array(result[2], V.shape, "attention_backward dV")

        def f(Q_=Q, K_=K, V_=V):
            return np.sum(attention_forward(Q_, K_, V_)[0] * g)

        _match(dV, numerical_gradient(lambda v: f(V_=v), V), "attention_backward dV")
        _match(dK, numerical_gradient(lambda v: f(K_=v), K), "attention_backward dK")
        _match(dQ, numerical_gradient(lambda v: f(Q_=v), Q), "attention_backward dQ")

    X, g = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    _, _, cache = attention_forward(X, X, X, causal=True)
    dQ, dK, dV = attention_backward(g, cache)
    _match(dQ + dK + dV, numerical_gradient(lambda x: np.sum(attention_forward(x, x, x, causal=True)[0] * g), X),
           "attention_backward with causal=True")
    print("attention_backward: all checks passed")



def _reference_heads(Q, K, V, n_heads, attention_forward):
    """Per-head outputs and weights, computed column group by column group."""
    size = Q.shape[-1] // n_heads
    outs, weights = [], []
    for h in range(n_heads):
        cols = slice(h * size, (h + 1) * size)
        out, w, _ = attention_forward(Q[..., cols], K[..., cols], V[..., cols])
        outs.append(out)
        weights.append(w)
    return np.concatenate(outs, axis=-1), np.stack(weights, axis=-3)


def multi_head_attention_forward(multi_head_attention_forward, attention_forward):
    rng = np.random.default_rng(4)
    for lead in ((), (2,)):
        Q, K, V = rng.normal(size=lead + (3, 6)), rng.normal(size=lead + (5, 6)), rng.normal(size=lead + (5, 6))
        for n_heads in (1, 2, 3):
            result = multi_head_attention_forward(Q, K, V, n_heads)
            assert isinstance(result, tuple) and len(result) == 3, \
                "multi_head_attention_forward must return (out, weights, cache)"
            expected_out, expected_weights = _reference_heads(Q, K, V, n_heads, attention_forward)
            what = f"with n_heads={n_heads} and inputs of shape {Q.shape}"
            out = _array(result[0], expected_out.shape, f"multi_head_attention_forward output {what}")
            weights = _array(result[1], expected_weights.shape, f"multi_head_attention_forward weights {what}")
            assert np.allclose(weights, expected_weights), \
                f"multi_head_attention_forward: wrong weights {what} (head h uses the h-th group of columns)"
            assert np.allclose(out, expected_out), \
                f"multi_head_attention_forward: wrong output {what} (the outputs of the heads go side by side)"
    print("multi_head_attention_forward: all checks passed")


def multi_head_attention_backward(multi_head_attention_forward, multi_head_attention_backward):
    rng = np.random.default_rng(5)
    for lead in ((), (2,)):
        Q, K, V = rng.normal(size=lead + (3, 4)), rng.normal(size=lead + (5, 4)), rng.normal(size=lead + (5, 4))
        g = rng.normal(size=lead + (3, 4))
        _, _, cache = multi_head_attention_forward(Q, K, V, 2)
        result = multi_head_attention_backward(g, cache)
        assert isinstance(result, tuple) and len(result) == 3, "multi_head_attention_backward must return (dQ, dK, dV)"
        dQ = _array(result[0], Q.shape, "multi_head_attention_backward dQ")
        dK = _array(result[1], K.shape, "multi_head_attention_backward dK")
        dV = _array(result[2], V.shape, "multi_head_attention_backward dV")

        def f(Q_=Q, K_=K, V_=V):
            return np.sum(multi_head_attention_forward(Q_, K_, V_, 2)[0] * g)

        _match(dV, numerical_gradient(lambda v: f(V_=v), V), "multi_head_attention_backward dV")
        _match(dK, numerical_gradient(lambda v: f(K_=v), K), "multi_head_attention_backward dK")
        _match(dQ, numerical_gradient(lambda v: f(Q_=v), Q), "multi_head_attention_backward dQ")
    print("multi_head_attention_backward: all checks passed")
