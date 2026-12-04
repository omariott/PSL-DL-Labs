import numpy as np

from minitorch.attention import Attention, MatMul, Softmax, causal_mask, positional_encoding
from minitorch.utils import numerical_gradient


def _softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _reference_attention(Q, K, V, causal=False):
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if causal:
        scores = np.where(causal_mask(scores.shape[-1]), scores, -np.inf)
    weights = _softmax(scores)
    return weights @ V, weights


# --- Softmax (provided) ----------------------------------------------------

def test_softmax_rows_sum_to_one_and_are_stable():
    z = np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]])
    a = Softmax()(z)
    assert np.all(np.isfinite(a)) and np.allclose(a.sum(axis=-1), 1)


def test_softmax_gradient():
    rng = np.random.default_rng(0)
    z, g = rng.normal(size=(2, 3, 5)), rng.normal(size=(2, 3, 5))
    layer = Softmax()
    layer(z)
    assert np.allclose(layer.backward(g), numerical_gradient(lambda z_: np.sum(_softmax(z_) * g), z), atol=1e-6)


# --- MatMul ----------------------------------------------------------------

def test_matmul_forward_2d_and_batched():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
    assert np.allclose(MatMul()(A, B), A @ B)
    A, B = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 4, 5))
    out = MatMul()(A, B)
    assert out.shape == (2, 3, 5) and np.allclose(out, A @ B)


def test_matmul_has_no_parameters():
    assert MatMul().parameters() == []


def test_matmul_backward_returns_two_gradients():
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 4, 5))
    layer = MatMul()
    layer(A, B)
    result = layer.backward(rng.normal(size=(2, 3, 5)))
    assert isinstance(result, tuple) and len(result) == 2, "backward must return (dA, dB)"
    assert result[0].shape == A.shape and result[1].shape == B.shape


def test_matmul_gradient():
    rng = np.random.default_rng(3)
    for shape_a, shape_b in [((3, 4), (4, 5)), ((2, 3, 4), (2, 4, 5))]:
        A, B = rng.normal(size=shape_a), rng.normal(size=shape_b)
        g = rng.normal(size=(A @ B).shape)
        layer = MatMul()
        layer(A, B)
        dA, dB = layer.backward(g)
        assert np.allclose(dA, numerical_gradient(lambda a: np.sum((a @ B) * g), A), atol=1e-6), "wrong dA"
        assert np.allclose(dB, numerical_gradient(lambda b: np.sum((A @ b) * g), B), atol=1e-6), "wrong dB"


# --- Attention -------------------------------------------------------------

def test_attention_forward_value_and_weights():
    rng = np.random.default_rng(4)
    Q, K, V = rng.normal(size=(3, 4)), rng.normal(size=(5, 4)), rng.normal(size=(5, 2))
    layer = Attention()
    out = layer(Q, K, V)
    expected, weights = _reference_attention(Q, K, V)
    assert out.shape == (3, 2)
    assert layer.weights is not None and layer.weights.shape == (3, 5), "keep the weights in self.weights"
    assert np.allclose(layer.weights.sum(axis=-1), 1), "every row of weights must sum to 1"
    assert np.allclose(layer.weights, weights), "wrong weights: did you divide the scores by sqrt(d)?"
    assert np.allclose(out, expected)


def test_attention_forward_batched():
    rng = np.random.default_rng(5)
    Q, K, V = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 6, 4)), rng.normal(size=(2, 6, 7))
    out = Attention()(Q, K, V)
    assert out.shape == (2, 3, 7)
    assert np.allclose(out, _reference_attention(Q, K, V)[0])


def test_attention_forward_causal_mask():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2, 5, 4))
    layer = Attention(causal=True)
    out = layer(X, X, X)
    assert np.allclose(np.triu(layer.weights, k=1), 0), "query i must give a weight of 0 to every key j > i"
    assert np.allclose(layer.weights.sum(axis=-1), 1), "every row of weights must still sum to 1"
    assert np.allclose(out, _reference_attention(X, X, X, causal=True)[0])
    X2 = X.copy()
    X2[:, -1] += 1.0
    assert np.allclose(layer(X2, X2, X2)[:, :-1], out[:, :-1]), "changing the last token changed earlier outputs"


def test_attention_has_no_parameters():
    assert Attention().parameters() == []


def _check_attention_gradients(causal, Q, K, V, g):
    layer = Attention(causal=causal)
    layer(Q, K, V)
    result = layer.backward(g)
    assert isinstance(result, tuple) and len(result) == 3, "backward must return (dQ, dK, dV)"
    dQ, dK, dV = result

    def f(Q_=Q, K_=K, V_=V):
        return np.sum(Attention(causal=causal)(Q_, K_, V_) * g)

    assert np.allclose(dQ, numerical_gradient(lambda v: f(Q_=v), Q), atol=1e-6), "wrong dQ"
    assert np.allclose(dK, numerical_gradient(lambda v: f(K_=v), K), atol=1e-6), "wrong dK"
    assert np.allclose(dV, numerical_gradient(lambda v: f(V_=v), V), atol=1e-6), "wrong dV"


def test_attention_backward_gradient():
    rng = np.random.default_rng(7)
    Q, K, V = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 5, 4)), rng.normal(size=(2, 5, 6))
    _check_attention_gradients(False, Q, K, V, rng.normal(size=(2, 3, 6)))


def test_attention_backward_gradient_causal():
    rng = np.random.default_rng(8)
    Q, K, V = rng.normal(size=(2, 4, 3)), rng.normal(size=(2, 4, 3)), rng.normal(size=(2, 4, 2))
    _check_attention_gradients(True, Q, K, V, rng.normal(size=(2, 4, 2)))


# --- Positional encoding ---------------------------------------------------

def test_positional_encoding_shape_and_first_columns():
    pe = positional_encoding(10, 8)
    p = np.arange(10)
    assert pe.shape == (10, 8)
    assert np.allclose(pe[:, 0], np.sin(p)) and np.allclose(pe[:, 1], np.cos(p)), "omega_0 = 1"


def test_positional_encoding_values():
    pe = positional_encoding(50, 16)
    for p in (0, 7, 49):
        for m in range(8):
            omega = 10000 ** (-2 * m / 16)
            assert np.isclose(pe[p, 2 * m], np.sin(omega * p)), f"wrong sin at position {p}, m = {m}"
            assert np.isclose(pe[p, 2 * m + 1], np.cos(omega * p)), f"wrong cos at position {p}, m = {m}"
