"""
minitorch.rnn
=============

Layers for sequences. All of them are batch-first, as in the rest of minitorch:

    a batch of token ids        has shape (N, T)        (integers)
    a batch of vector sequences has shape (N, T, D)
    the hidden states           have shape (N, T, H)

where N is the batch size, T the number of time steps, D the size of an input vector and
H the size of the hidden state. Weights follow the convention of Linear: inputs are
multiplied on the right by the transposed weight, x @ W.T + b.

The step functions (rnn_step_forward, ...) work on one time step and on plain NumPy arrays.
The modules (RNN, LSTM, GRU) loop over time and call them with the .data of their Parameters.
Bidirectional (Lab 11) runs two of these modules over a sequence, in opposite directions.
"""

import numpy as np

from .module import Module, Parameter


def sigmoid(a):
    """Elementwise sigmoid, written with tanh so that it never overflows (provided)."""
    return 0.5 * (1.0 + np.tanh(0.5 * a))


# --- Embedding -------------------------------------------------------------

class Embedding(Module):
    """Lookup table: token id k is mapped to row k of weight.

    weight has shape (num_embeddings, embedding_dim): one learned vector per token.
    forward takes an integer array idx of any shape and returns an array of shape
    idx.shape + (embedding_dim,). This is the same as multiplying one-hot vectors by weight,
    without building the one-hot vectors.
    """

    def __init__(self, num_embeddings, embedding_dim):
        self.weight = Parameter(np.random.randn(num_embeddings, embedding_dim))
        self.cache = None

    def parameters(self):
        return [self.weight]

    def forward(self, idx):
        """Rows of weight.data selected by the integer array idx. Saves what backward needs."""
        self.cache = idx
        return self.weight.data[idx]

    def backward(self, grad):
        """grad has shape idx.shape + (embedding_dim,).

        Adds the gradient with respect to weight to weight.grad. A token that appears several
        times in idx receives the SUM of the gradients of all its occurrences (use np.add.at).
        The input holds integers, which have no gradient, so it returns None.
        """
        np.add.at(self.weight.grad, self.cache, grad)
        return None


# --- Vanilla RNN -----------------------------------------------------------

def rnn_step_forward(x, h_prev, w_ih, w_hh, b):
    """One step of a vanilla RNN: h = tanh(x @ w_ih.T + h_prev @ w_hh.T + b).

    x: (N, D), h_prev: (N, H), w_ih: (H, D), w_hh: (H, H), b: (H,).
    Returns (h, cache), with h of shape (N, H).
    """
    h = np.tanh(x @ w_ih.T + h_prev @ w_hh.T + b)
    cache = (x, h_prev, h)
    return h, cache


def rnn_step_backward(dh, cache, w_ih, w_hh):
    """Backward of rnn_step_forward.

    dh: (N, H), the gradient of the loss with respect to h.
    Returns (dx, dh_prev, dw_ih, dw_hh, db), each with the shape of the quantity it is the
    gradient of.
    """
    x, h_prev, h = cache
    da = dh * (1 - h ** 2)              # through tanh: tanh'(a) = 1 - tanh(a)^2
    dx = da @ w_ih
    dh_prev = da @ w_hh
    dw_ih = da.T @ x
    dw_hh = da.T @ h_prev
    db = da.sum(axis=0)
    return dx, dh_prev, dw_ih, dw_hh, db


class RNN(Module):
    """Vanilla RNN layer: runs rnn_step_forward over the T steps of a batch of sequences.

    Parameters: weight_ih (hidden_size, input_size), weight_hh (hidden_size, hidden_size) and
    bias (hidden_size,). The initial hidden state h0 is zero.
    """

    def __init__(self, input_size, hidden_size):
        self.hidden_size = hidden_size
        k = 1 / np.sqrt(hidden_size)                    # as in PyTorch: U(-k, k)
        self.weight_ih = Parameter(np.random.uniform(-k, k, (hidden_size, input_size)))
        self.weight_hh = Parameter(np.random.uniform(-k, k, (hidden_size, hidden_size)))
        self.bias = Parameter(np.zeros(hidden_size))
        self.cache = None

    def parameters(self):
        return [self.weight_ih, self.weight_hh, self.bias]

    def forward(self, x):
        """x: (N, T, input_size). Returns the hidden states of all steps, (N, T, hidden_size).

        Saves the list of the caches of the T steps in self.cache.
        """
        N, T, _ = x.shape
        h = np.zeros((N, self.hidden_size))
        hs = np.zeros((N, T, self.hidden_size))
        caches = []
        for t in range(T):
            h, cache = rnn_step_forward(x[:, t], h, self.weight_ih.data, self.weight_hh.data, self.bias.data)
            hs[:, t] = h
            caches.append(cache)
        self.cache = caches
        return hs

    def backward(self, grad):
        """grad: (N, T, hidden_size), the gradient of the loss with respect to every h_t.

        Backpropagation through time: adds the gradients of the three parameters, summed over
        the steps, to their .grad and returns the gradient with respect to x, (N, T, input_size).
        """
        caches = self.cache
        N, T, H = grad.shape
        dx = np.zeros((N, T, self.weight_ih.shape[1]))
        dh_next = np.zeros((N, H))                      # gradient arriving from step t + 1
        for t in reversed(range(T)):
            dx[:, t], dh_next, dw_ih, dw_hh, db = rnn_step_backward(
                grad[:, t] + dh_next, caches[t], self.weight_ih.data, self.weight_hh.data)
            self.weight_ih.grad += dw_ih
            self.weight_hh.grad += dw_hh
            self.bias.grad += db
        return dx


# --- LSTM (optional) ------------------------------------------------------------------

def lstm_step_forward(x, h_prev, c_prev, w_ih, w_hh, b):
    """One step of an LSTM.

    x: (N, D), h_prev and c_prev: (N, H), w_ih: (4H, D), w_hh: (4H, H), b: (4H,).
    The pre-activation a = x @ w_ih.T + h_prev @ w_hh.T + b, of shape (N, 4H), is split into
    four blocks of H columns, in the order i, f, o, g:

        i = sigmoid(a_i)   f = sigmoid(a_f)   o = sigmoid(a_o)   g = tanh(a_g)
        c = f * c_prev + i * g
        h = o * tanh(c)

    Returns (h, c, cache) with cache = (x, h_prev, c_prev, i, f, o, g, c), in this order:
    the provided lstm_step_backward reads it.
    """
    H = h_prev.shape[1]
    a = x @ w_ih.T + h_prev @ w_hh.T + b
    i = sigmoid(a[:, :H])
    f = sigmoid(a[:, H:2 * H])
    o = sigmoid(a[:, 2 * H:3 * H])
    g = np.tanh(a[:, 3 * H:])
    c = f * c_prev + i * g
    h = o * np.tanh(c)
    cache = (x, h_prev, c_prev, i, f, o, g, c)
    return h, c, cache


def lstm_step_backward(dh, dc, cache, w_ih, w_hh):
    """Backward of lstm_step_forward (provided).

    dh: (N, H), the gradient of the loss with respect to h (output layer + next step).
    dc: (N, H), the gradient with respect to c that arrives from the next step.
    Returns (dx, dh_prev, dc_prev, dw_ih, dw_hh, db).
    """
    x, h_prev, c_prev, i, f, o, g, c = cache
    tanh_c = np.tanh(c)
    do = dh * tanh_c
    dc = dc + dh * o * (1 - tanh_c ** 2)              # the cell highway + the path through h
    df = dc * c_prev
    di = dc * g
    dg = dc * i
    dc_prev = dc * f
    da = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
    dx = da @ w_ih
    dh_prev = da @ w_hh
    dw_ih = da.T @ x
    dw_hh = da.T @ h_prev
    db = da.sum(axis=0)
    return dx, dh_prev, dc_prev, dw_ih, dw_hh, db


class LSTM(Module):
    """LSTM layer: runs lstm_step_forward over the T steps of a batch of sequences.

    Parameters: weight_ih (4 * hidden_size, input_size), weight_hh (4 * hidden_size, hidden_size)
    and bias (4 * hidden_size,), with the blocks in the order i, f, o, g. The bias of the forget
    gate starts at 1, so that the cell starts out remembering. h0 and c0 are zero.
    """

    def __init__(self, input_size, hidden_size):
        self.hidden_size = hidden_size
        H = hidden_size
        k = 1 / np.sqrt(H)
        self.weight_ih = Parameter(np.random.uniform(-k, k, (4 * H, input_size)))
        self.weight_hh = Parameter(np.random.uniform(-k, k, (4 * H, H)))
        self.bias = Parameter(np.zeros(4 * H))
        self.bias.data[H:2 * H] = 1.0                   # forget gate
        self.cache = None

    def parameters(self):
        return [self.weight_ih, self.weight_hh, self.bias]

    def forward(self, x):
        """x: (N, T, input_size). Returns the hidden states h of all steps, (N, T, hidden_size).

        Saves the list of the caches of the T steps in self.cache.
        """
        N, T, _ = x.shape
        h = np.zeros((N, self.hidden_size))
        c = np.zeros((N, self.hidden_size))
        hs = np.zeros((N, T, self.hidden_size))
        caches = []
        for t in range(T):
            h, c, cache = lstm_step_forward(x[:, t], h, c, self.weight_ih.data, self.weight_hh.data, self.bias.data)
            hs[:, t] = h
            caches.append(cache)
        self.cache = caches
        return hs

    def backward(self, grad):
        """grad: (N, T, hidden_size). Same as RNN.backward, with two signals carried back in time:
        the gradient with respect to h and the gradient with respect to c.
        """
        caches = self.cache
        N, T, H = grad.shape
        dx = np.zeros((N, T, self.weight_ih.shape[1]))
        dh_next = np.zeros((N, H))
        dc_next = np.zeros((N, H))
        for t in reversed(range(T)):
            dx[:, t], dh_next, dc_next, dw_ih, dw_hh, db = lstm_step_backward(
                grad[:, t] + dh_next, dc_next, caches[t], self.weight_ih.data, self.weight_hh.data)
            self.weight_ih.grad += dw_ih
            self.weight_hh.grad += dw_hh
            self.bias.grad += db
        return dx


# --- GRU (optional) --------------------------------------------------------

def gru_step_forward(x, h_prev, w_ih, w_hh, b):
    """One step of a GRU.

    x: (N, D), h_prev: (N, H), w_ih: (3H, D), w_hh: (3H, H), b: (3H,), with the blocks of H rows
    (of w_ih and w_hh) and of H entries (of b) in the order z, r, n:

        z = sigmoid(x @ w_ih_z.T + h_prev @ w_hh_z.T + b_z)              update gate
        r = sigmoid(x @ w_ih_r.T + h_prev @ w_hh_r.T + b_r)              reset gate
        n = tanh(x @ w_ih_n.T + (r * h_prev) @ w_hh_n.T + b_n)           candidate
        h = (1 - z) * h_prev + z * n

    Returns (h, cache), with h of shape (N, H).
    """
    H = h_prev.shape[1]
    ax = x @ w_ih.T + b                                 # input part of the three blocks
    a_zr = ax[:, :2 * H] + h_prev @ w_hh[:2 * H].T
    z = sigmoid(a_zr[:, :H])
    r = sigmoid(a_zr[:, H:])
    rh = r * h_prev
    n = np.tanh(ax[:, 2 * H:] + rh @ w_hh[2 * H:].T)
    h = (1 - z) * h_prev + z * n
    cache = (x, h_prev, z, r, rh, n)
    return h, cache


def gru_step_backward(dh, cache, w_ih, w_hh):
    """Backward of gru_step_forward.

    dh: (N, H). Returns (dx, dh_prev, dw_ih, dw_hh, db).
    """
    x, h_prev, z, r, rh, n = cache
    H = h_prev.shape[1]
    dz = dh * (n - h_prev)
    dn = dh * z
    dh_prev = dh * (1 - z)                              # the additive path
    da_n = dn * (1 - n ** 2)
    drh = da_n @ w_hh[2 * H:]
    dr = drh * h_prev
    dh_prev += drh * r
    da_zr = np.concatenate([dz * z * (1 - z), dr * r * (1 - r)], axis=1)
    dh_prev += da_zr @ w_hh[:2 * H]
    da = np.concatenate([da_zr, da_n], axis=1)          # pre-activations of the input part
    dx = da @ w_ih
    dw_ih = da.T @ x
    dw_hh = np.concatenate([da_zr.T @ h_prev, da_n.T @ rh], axis=0)
    db = da.sum(axis=0)
    return dx, dh_prev, dw_ih, dw_hh, db


class GRU(Module):
    """GRU layer: runs gru_step_forward over the T steps of a batch of sequences.

    Parameters: weight_ih (3 * hidden_size, input_size), weight_hh (3 * hidden_size, hidden_size)
    and bias (3 * hidden_size,), with the blocks in the order z, r, n. h0 is zero.
    """

    def __init__(self, input_size, hidden_size):
        self.hidden_size = hidden_size
        H = hidden_size
        k = 1 / np.sqrt(H)
        self.weight_ih = Parameter(np.random.uniform(-k, k, (3 * H, input_size)))
        self.weight_hh = Parameter(np.random.uniform(-k, k, (3 * H, H)))
        self.bias = Parameter(np.zeros(3 * H))
        self.cache = None

    def parameters(self):
        return [self.weight_ih, self.weight_hh, self.bias]

    def forward(self, x):
        """x: (N, T, input_size). Returns the hidden states of all steps, (N, T, hidden_size)."""
        N, T, _ = x.shape
        h = np.zeros((N, self.hidden_size))
        hs = np.zeros((N, T, self.hidden_size))
        caches = []
        for t in range(T):
            h, cache = gru_step_forward(x[:, t], h, self.weight_ih.data, self.weight_hh.data, self.bias.data)
            hs[:, t] = h
            caches.append(cache)
        self.cache = caches
        return hs

    def backward(self, grad):
        """grad: (N, T, hidden_size). Returns the gradient with respect to x, (N, T, input_size)."""
        caches = self.cache
        N, T, H = grad.shape
        dx = np.zeros((N, T, self.weight_ih.shape[1]))
        dh_next = np.zeros((N, H))
        for t in reversed(range(T)):
            dx[:, t], dh_next, dw_ih, dw_hh, db = gru_step_backward(
                grad[:, t] + dh_next, caches[t], self.weight_ih.data, self.weight_hh.data)
            self.weight_ih.grad += dw_ih
            self.weight_hh.grad += dw_hh
            self.bias.grad += db
        return dx


# --- Bidirectional ---------------------------------------------------------

class Bidirectional(Module):
    """Two recurrent layers of the same kind (RNN, LSTM or GRU) that read a sequence in opposite directions.

    forward_layer reads the steps 0, 1, ..., T-1 and backward_layer reads the steps T-1, ..., 1, 0. The output
    at step t puts side by side the hidden state of forward_layer at step t (it has read x_0 ... x_t) and the
    hidden state of backward_layer at step t (it has read x_{T-1} ... x_t):

        x: (N, T, input_size)  ->  output: (N, T, 2 * hidden_size), [forward | backward] on the last axis.

    The two layers have their own parameters. No new recurrence is written: both are the layers of Lab 9.
    """

    def __init__(self, cell, input_size, hidden_size):
        self.hidden_size = hidden_size
        self.forward_layer = cell(input_size, hidden_size)
        self.backward_layer = cell(input_size, hidden_size)

    def children(self):
        return [self.forward_layer, self.backward_layer]

    def parameters(self):
        return self.forward_layer.parameters() + self.backward_layer.parameters()

    def forward(self, x):
        """x: (N, T, input_size). Returns (N, T, 2 * hidden_size)."""
        ...

    def backward(self, grad):
        """grad: (N, T, 2 * hidden_size). Returns the gradient with respect to x, (N, T, input_size)."""
        ...
