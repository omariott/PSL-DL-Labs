import numpy as np

from minitorch.layer import Linear
from minitorch.module import Parameter
from minitorch.rnn import (GRU, LSTM, RNN, Bidirectional, Embedding, gru_step_backward, gru_step_forward,
                           lstm_step_backward, lstm_step_forward, rnn_step_backward, rnn_step_forward, sigmoid)
from minitorch.utils import check_module, clip_grad_norm_, numerical_gradient


def _randomize(module, rng, scale=0.5):
    # larger weights than the default initialization, so that the gradient checks test every term
    for p in module.parameters():
        p.data[...] = rng.normal(size=p.shape) * scale


# --- Embedding -------------------------------------------------------------

def test_embedding_forward_is_a_lookup():
    emb = Embedding(5, 3)
    idx = np.array([[0, 4, 4], [2, 1, 0]])
    out = emb(idx)
    assert out.shape == (2, 3, 3)
    assert np.allclose(out, emb.weight.data[idx])


def test_embedding_is_one_hot_times_weight():
    emb = Embedding(5, 3)
    idx = np.array([3, 1])
    one_hot = np.eye(5)[idx]
    assert np.allclose(emb(idx), one_hot @ emb.weight.data)


def test_embedding_gradient_with_repeated_tokens():
    rng = np.random.default_rng(0)
    emb = Embedding(6, 3)
    idx = np.array([[1, 2, 1], [0, 1, 5]])        # token 1 appears three times
    g = rng.normal(size=(2, 3, 3))
    emb(idx)
    assert emb.backward(g) is None
    numerical = numerical_gradient(lambda w: np.sum(w[idx] * g), emb.weight.data)
    assert np.allclose(emb.weight.grad, numerical), "a repeated token must receive the sum of its gradients"


def test_embedding_gradients_accumulate():
    emb = Embedding(4, 2)
    idx = np.array([0, 0, 3])
    g = np.ones((3, 2))
    emb(idx)
    emb.backward(g)
    emb.backward(g)
    assert np.allclose(emb.weight.grad[0], 4) and np.allclose(emb.weight.grad[3], 2)


# --- Vanilla RNN -----------------------------------------------------------

def test_rnn_step_forward_value():
    rng = np.random.default_rng(0)
    x, h_prev = rng.normal(size=(4, 3)), rng.normal(size=(4, 5))
    w_ih, w_hh, b = rng.normal(size=(5, 3)), rng.normal(size=(5, 5)), rng.normal(size=5)
    h, _ = rnn_step_forward(x, h_prev, w_ih, w_hh, b)
    assert h.shape == (4, 5)
    assert np.allclose(h, np.tanh(x @ w_ih.T + h_prev @ w_hh.T + b))


def test_rnn_step_backward_gradients():
    rng = np.random.default_rng(1)
    x, h_prev = rng.normal(size=(4, 3)), rng.normal(size=(4, 5))
    w_ih, w_hh, b = rng.normal(size=(5, 3)) * 0.5, rng.normal(size=(5, 5)) * 0.5, rng.normal(size=5)
    g = rng.normal(size=(4, 5))
    _, cache = rnn_step_forward(x, h_prev, w_ih, w_hh, b)
    dx, dh_prev, dw_ih, dw_hh, db = rnn_step_backward(g, cache, w_ih, w_hh)

    def f(x_=x, h_=h_prev, wi=w_ih, wh=w_hh, b_=b):
        return np.sum(rnn_step_forward(x_, h_, wi, wh, b_)[0] * g)

    assert np.allclose(dx, numerical_gradient(lambda v: f(x_=v), x), atol=1e-6), "wrong dx"
    assert np.allclose(dh_prev, numerical_gradient(lambda v: f(h_=v), h_prev), atol=1e-6), "wrong dh_prev"
    assert np.allclose(dw_ih, numerical_gradient(lambda v: f(wi=v), w_ih), atol=1e-6), "wrong dw_ih"
    assert np.allclose(dw_hh, numerical_gradient(lambda v: f(wh=v), w_hh), atol=1e-6), "wrong dw_hh"
    assert np.allclose(db, numerical_gradient(lambda v: f(b_=v), b), atol=1e-6), "wrong db"


def test_rnn_parameter_shapes():
    rnn = RNN(3, 5)
    assert rnn.weight_ih.shape == (5, 3) and rnn.weight_hh.shape == (5, 5) and rnn.bias.shape == (5,)
    assert rnn.parameters() == [rnn.weight_ih, rnn.weight_hh, rnn.bias]


def test_rnn_forward_matches_a_loop_of_steps():
    rng = np.random.default_rng(2)
    rnn = RNN(3, 5)
    _randomize(rnn, rng)
    x = rng.normal(size=(2, 4, 3))
    hs = rnn(x)
    assert hs.shape == (2, 4, 5)
    h = np.zeros((2, 5))
    for t in range(4):
        h = np.tanh(x[:, t] @ rnn.weight_ih.data.T + h @ rnn.weight_hh.data.T + rnn.bias.data)
        assert np.allclose(hs[:, t], h), f"wrong hidden state at step {t}"


def test_rnn_gradient():
    rng = np.random.default_rng(3)
    rnn = RNN(3, 5)
    _randomize(rnn, rng)
    check_module(rnn, rng.normal(size=(2, 4, 3)))


def test_rnn_gradients_accumulate():
    rng = np.random.default_rng(4)
    rnn = RNN(3, 5)
    x, g = rng.normal(size=(2, 4, 3)), rng.normal(size=(2, 4, 5))
    rnn(x)
    rnn.backward(g)
    once = [p.grad.copy() for p in rnn.parameters()]
    rnn(x)
    rnn.backward(g)
    for p, g1 in zip(rnn.parameters(), once):
        assert np.allclose(p.grad, 2 * g1), "backward must add to .grad (+=), not overwrite it"


def test_rnn_parameter_count_of_the_lecture():
    # the lecture example: D = 100, H = 256, V = 10
    params = RNN(100, 256).parameters() + Linear(256, 10).parameters()
    assert sum(p.data.size for p in params) == 93_962


# --- LSTM ------------------------------------------------------------------

def test_lstm_step_forward_value():
    rng = np.random.default_rng(5)
    N, D, H = 3, 2, 4
    x, h_prev, c_prev = rng.normal(size=(N, D)), rng.normal(size=(N, H)), rng.normal(size=(N, H))
    w_ih, w_hh, b = rng.normal(size=(4 * H, D)), rng.normal(size=(4 * H, H)), rng.normal(size=4 * H)
    h, c, cache = lstm_step_forward(x, h_prev, c_prev, w_ih, w_hh, b)
    a = x @ w_ih.T + h_prev @ w_hh.T + b
    i, f, o, g = sigmoid(a[:, :H]), sigmoid(a[:, H:2 * H]), sigmoid(a[:, 2 * H:3 * H]), np.tanh(a[:, 3 * H:])
    assert np.allclose(c, f * c_prev + i * g), "wrong cell state c (gate order is i, f, o, g)"
    assert np.allclose(h, o * np.tanh(c)), "wrong hidden state h"
    assert len(cache) == 8, "cache must be (x, h_prev, c_prev, i, f, o, g, c)"
    for name, got, expected in zip("x h_prev c_prev i f o g c".split(), cache, (x, h_prev, c_prev, i, f, o, g, c)):
        assert np.allclose(got, expected), f"cache entry {name} is wrong"


def test_lstm_step_with_provided_backward():
    rng = np.random.default_rng(6)
    N, D, H = 3, 2, 4
    x, h_prev, c_prev = rng.normal(size=(N, D)), rng.normal(size=(N, H)), rng.normal(size=(N, H))
    w_ih, w_hh, b = rng.normal(size=(4 * H, D)) * 0.5, rng.normal(size=(4 * H, H)) * 0.5, rng.normal(size=4 * H)
    gh, gc = rng.normal(size=(N, H)), rng.normal(size=(N, H))
    _, _, cache = lstm_step_forward(x, h_prev, c_prev, w_ih, w_hh, b)
    dx, dh_prev, dc_prev, *_ = lstm_step_backward(gh, gc, cache, w_ih, w_hh)

    def f(x_=x, h_=h_prev, c_=c_prev):
        h, c, _ = lstm_step_forward(x_, h_, c_, w_ih, w_hh, b)
        return np.sum(h * gh) + np.sum(c * gc)

    assert np.allclose(dx, numerical_gradient(lambda v: f(x_=v), x), atol=1e-6)
    assert np.allclose(dh_prev, numerical_gradient(lambda v: f(h_=v), h_prev), atol=1e-6)
    assert np.allclose(dc_prev, numerical_gradient(lambda v: f(c_=v), c_prev), atol=1e-6)


def test_lstm_parameters_and_forget_bias():
    lstm = LSTM(100, 256)
    assert lstm.weight_ih.shape == (1024, 100) and lstm.weight_hh.shape == (1024, 256)
    assert sum(p.data.size for p in lstm.parameters()) == 365_568      # as in the lecture
    assert np.allclose(lstm.bias.data[256:512], 1.0), "the forget-gate bias starts at 1"


def test_lstm_forward_shape():
    assert LSTM(3, 5)(np.zeros((2, 4, 3))).shape == (2, 4, 5)


def test_lstm_gradient():
    rng = np.random.default_rng(7)
    lstm = LSTM(3, 4)
    _randomize(lstm, rng)
    check_module(lstm, rng.normal(size=(2, 5, 3)))


# --- GRU (optional) --------------------------------------------------------

def test_gru_step_forward_value():
    rng = np.random.default_rng(8)
    N, D, H = 3, 2, 4
    x, h_prev = rng.normal(size=(N, D)), rng.normal(size=(N, H))
    w_ih, w_hh, b = rng.normal(size=(3 * H, D)), rng.normal(size=(3 * H, H)), rng.normal(size=3 * H)
    h, _ = gru_step_forward(x, h_prev, w_ih, w_hh, b)
    z = sigmoid(x @ w_ih[:H].T + h_prev @ w_hh[:H].T + b[:H])
    r = sigmoid(x @ w_ih[H:2 * H].T + h_prev @ w_hh[H:2 * H].T + b[H:2 * H])
    n = np.tanh(x @ w_ih[2 * H:].T + (r * h_prev) @ w_hh[2 * H:].T + b[2 * H:])
    assert np.allclose(h, (1 - z) * h_prev + z * n)


def test_gru_step_backward_gradients():
    rng = np.random.default_rng(9)
    N, D, H = 3, 2, 4
    x, h_prev = rng.normal(size=(N, D)), rng.normal(size=(N, H))
    w_ih, w_hh, b = rng.normal(size=(3 * H, D)) * 0.5, rng.normal(size=(3 * H, H)) * 0.5, rng.normal(size=3 * H)
    g = rng.normal(size=(N, H))
    _, cache = gru_step_forward(x, h_prev, w_ih, w_hh, b)
    dx, dh_prev, dw_ih, dw_hh, db = gru_step_backward(g, cache, w_ih, w_hh)

    def f(x_=x, h_=h_prev, wi=w_ih, wh=w_hh, b_=b):
        return np.sum(gru_step_forward(x_, h_, wi, wh, b_)[0] * g)

    assert np.allclose(dx, numerical_gradient(lambda v: f(x_=v), x), atol=1e-6), "wrong dx"
    assert np.allclose(dh_prev, numerical_gradient(lambda v: f(h_=v), h_prev), atol=1e-6), "wrong dh_prev"
    assert np.allclose(dw_ih, numerical_gradient(lambda v: f(wi=v), w_ih), atol=1e-6), "wrong dw_ih"
    assert np.allclose(dw_hh, numerical_gradient(lambda v: f(wh=v), w_hh), atol=1e-6), "wrong dw_hh"
    assert np.allclose(db, numerical_gradient(lambda v: f(b_=v), b), atol=1e-6), "wrong db"


def test_gru_parameter_count():
    assert sum(p.data.size for p in GRU(100, 256).parameters()) == 274_176      # as in the lecture


def test_gru_gradient():
    rng = np.random.default_rng(10)
    gru = GRU(3, 4)
    _randomize(gru, rng)
    check_module(gru, rng.normal(size=(2, 5, 3)))


# --- Gradient clipping -----------------------------------------------------

def _params_with_grads(*grads):
    params = []
    for g in grads:
        p = Parameter(np.zeros_like(g))
        p.grad[...] = g
        params.append(p)
    return params


def test_clip_grad_norm_scales_large_gradients():
    params = _params_with_grads(np.array([3.0, 0.0]), np.array([[0.0], [4.0]]))     # global norm 5
    norm = clip_grad_norm_(params, 1.0)
    assert np.isclose(norm, 5.0), "must return the norm before clipping"
    assert np.allclose(params[0].grad, [0.6, 0.0]) and np.allclose(params[1].grad, [[0.0], [0.8]])


def test_clip_grad_norm_leaves_small_gradients_unchanged():
    params = _params_with_grads(np.array([0.3, 0.4]))
    norm = clip_grad_norm_(params, 1.0)
    assert np.isclose(norm, 0.5)
    assert np.allclose(params[0].grad, [0.3, 0.4])


def test_clip_grad_norm_is_in_place():
    params = _params_with_grads(np.array([30.0, 40.0]))
    grad = params[0].grad
    clip_grad_norm_(params, 5.0)
    assert params[0].grad is grad, "modify p.grad in place (p.grad *= ...), do not replace it"
    assert np.allclose(grad, [3.0, 4.0])


# --- Bidirectional (Lab 11) ------------------------------------------------

def test_bidirectional_shape_and_parameters():
    layer = Bidirectional(LSTM, 3, 4)
    assert layer(np.zeros((2, 6, 3))).shape == (2, 6, 8)
    assert len(layer.parameters()) == 6
    assert sum(p.data.size for p in layer.parameters()) == 2 * sum(p.data.size for p in LSTM(3, 4).parameters())


def test_bidirectional_halves_are_the_two_directions():
    rng = np.random.default_rng(20)
    layer = Bidirectional(RNN, 3, 4)
    _randomize(layer, rng)
    x = rng.normal(size=(2, 5, 3))
    out = layer(x)
    assert np.allclose(out[:, :, :4], layer.forward_layer(x)), "first half: forward_layer on x"
    assert np.allclose(out[:, :, 4:], layer.backward_layer(x[:, ::-1])[:, ::-1]), \
        "second half: backward_layer on the reversed x, put back in the original order"


def test_bidirectional_dependencies():
    rng = np.random.default_rng(21)
    layer = Bidirectional(LSTM, 3, 4)
    _randomize(layer, rng)
    x = rng.normal(size=(1, 6, 3))
    out = layer(x)
    x2 = x.copy()
    x2[:, 2] += 1.0                                            # change step 2 only
    out2 = layer(x2)
    assert np.allclose(out2[:, :2, :4], out[:, :2, :4]), "forward half before step 2 must not change"
    assert np.allclose(out2[:, 3:, 4:], out[:, 3:, 4:]), "backward half after step 2 must not change"
    assert not np.allclose(out2[:, 0, 4:], out[:, 0, 4:]), "backward half at step 0 has read step 2"


def test_bidirectional_gradient():
    rng = np.random.default_rng(22)
    for cell in (RNN, LSTM, GRU):
        layer = Bidirectional(cell, 3, 4)
        _randomize(layer, rng)
        check_module(layer, rng.normal(size=(2, 5, 3)))
