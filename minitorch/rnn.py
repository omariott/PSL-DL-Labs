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
        ...

    def backward(self, grad):
        """grad has shape idx.shape + (embedding_dim,).

        Adds the gradient with respect to weight to weight.grad. A token that appears several
        times in idx receives the SUM of the gradients of all its occurrences (use np.add.at).
        The input holds integers, which have no gradient, so it returns None.
        """
        ...


# --- Vanilla RNN -----------------------------------------------------------

def rnn_step_forward(x, h_prev, w_ih, w_hh, b):
    """One step of a vanilla RNN: h = tanh(x @ w_ih.T + h_prev @ w_hh.T + b).

    x: (N, D), h_prev: (N, H), w_ih: (H, D), w_hh: (H, H), b: (H,).
    Returns (h, cache), with h of shape (N, H).
    """
    ...


def rnn_step_backward(dh, cache, w_ih, w_hh):
    """Backward of rnn_step_forward.

    dh: (N, H), the gradient of the loss with respect to h.
    Returns (dx, dh_prev, dw_ih, dw_hh, db), each with the shape of the quantity it is the
    gradient of.
    """
    ...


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
        ...

    def backward(self, grad):
        """grad: (N, T, hidden_size), the gradient of the loss with respect to every h_t.

        Backpropagation through time: adds the gradients of the three parameters, summed over
        the steps, to their .grad and returns the gradient with respect to x, (N, T, input_size).
        """
        ...


# --- LSTM ------------------------------------------------------------------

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
    ...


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
        ...

    def backward(self, grad):
        """grad: (N, T, hidden_size). Same as RNN.backward, with two signals carried back in time:
        the gradient with respect to h and the gradient with respect to c.
        """
        ...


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
    ...


def gru_step_backward(dh, cache, w_ih, w_hh):
    """Backward of gru_step_forward.

    dh: (N, H). Returns (dx, dh_prev, dw_ih, dw_hh, db).
    """
    ...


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
        ...

    def backward(self, grad):
        """grad: (N, T, hidden_size). Returns the gradient with respect to x, (N, T, input_size)."""
        ...
