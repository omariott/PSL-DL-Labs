"""
minitorch.ctc
=============

Connectionist temporal classification (Graves, Fernandez, Gomez & Schmidhuber, 2006).

For an utterance of T frames, the network gives each frame a score for each of C symbols; symbol 0 is the
blank. log_probs, of shape (T, C), holds the log-softmax of these scores: row t is the log of the distribution
y^t of frame t. A target is an int array of L symbol ids, without blanks.

The dynamic programming works on the extended target, the target with a blank before, between and after its
symbols: [c, a, t] becomes [-, c, -, a, -, t, -], with S = 2L + 1 states. All probabilities are kept as
logarithms, since a product of T probabilities quickly falls below the smallest float: a sum of probabilities
becomes np.logaddexp of their logarithms, and probability 0 is -inf.
"""

import numpy as np

from .module import Module

BLANK = 0


def log_softmax(z):
    """Log of the softmax over the last axis, computed in a numerically stable way (provided)."""
    shifted = z - z.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def extend_with_blanks(target, blank=BLANK):
    """The extended target: [c, a, t] -> [blank, c, blank, a, blank, t, blank], an int array of 2L + 1 ids
    (provided)."""
    ext = np.full(2 * len(target) + 1, blank, dtype=np.int64)
    ext[1::2] = target
    return ext


def ctc_collapse(path, blank=BLANK):
    """The many-to-one map B of CTC: merge repeated symbols, then remove the blanks.

    path is a sequence of symbol ids, one per frame. Returns a list of ints. With '-' the blank,
    s s s - p - e e - e c c - h h -  gives  s p e e c h: the blank between the two e's keeps them apart.
    """
    ...


def ctc_greedy_decode(log_probs, blank=BLANK):
    """Greedy decoding: the most likely symbol of every frame, then ctc_collapse (provided).

    log_probs: (T, C). Returns a list of ints.
    """
    return ctc_collapse(np.argmax(log_probs, axis=-1), blank)


def ctc_alpha(log_probs, target, blank=BLANK):
    """Forward variables of CTC, as logarithms (provided).

    log_probs: (T, C), target: int array of L ids. With ext = extend_with_blanks(target) (S = 2L + 1 states),
    alpha[t, s] is the log of the total probability of the paths of frames 0..t that end in state s, that is
    whose collapse is the beginning of the target up to ext[s]. It includes the output of frame t:

        alpha[0, 0] = log y^0[blank],  alpha[0, 1] = log y^0[ext[1]],  alpha[0, s] = -inf for s >= 2
        alpha[t, s] = logaddexp(alpha[t-1, s], alpha[t-1, s-1], alpha[t-1, s-2] if skip allowed) + log y^t[ext[s]]

    From state s - 2, a path may skip the blank s - 1 only if ext[s] is not a blank and ext[s] != ext[s - 2]
    (otherwise two equal symbols would merge). Returns alpha, of shape (T, S).
    """
    ext = extend_with_blanks(target, blank)
    T, S = len(log_probs), len(ext)
    can_skip = np.zeros(S, dtype=bool)                  # can_skip[s]: state s can be reached from s - 2
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    alpha = np.full((T, S), -np.inf)
    alpha[0, 0] = log_probs[0, ext[0]]
    if S > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        previous = alpha[t - 1]
        a = previous.copy()                                                     # stay in state s
        a[1:] = np.logaddexp(a[1:], previous[:-1])                              # come from s - 1
        a[2:] = np.where(can_skip[2:], np.logaddexp(a[2:], previous[:-2]), a[2:])  # skip a blank from s - 2
        alpha[t] = a + log_probs[t, ext]
    return alpha


def ctc_beta(log_probs, target, blank=BLANK):
    """Backward variables of CTC, as logarithms (provided): the same recursion, run from the last frame to the first.

    beta[t, s] is the log of the total probability of the frames t+1..T-1, given that the path is in state s at
    frame t, over the ways to finish the target from there. It does NOT include the output of frame t:

        beta[T-1, S-1] = beta[T-1, S-2] = 0 (a path may end on the last blank or the last symbol), -inf elsewhere
        beta[t, s] = logaddexp over the states s' in {s, s+1, s+2 if s+2 can be reached from s}
                     of beta[t+1, s'] + log y^{t+1}[ext[s']]

    With these conventions, logaddexp over s of alpha[t, s] + beta[t, s] is log p(target | x) at every frame t.
    Returns beta, of shape (T, S).
    """
    ext = extend_with_blanks(target, blank)
    T, S = len(log_probs), len(ext)
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    beta = np.full((T, S), -np.inf)
    beta[T - 1, S - 1] = 0.0
    if S > 1:
        beta[T - 1, S - 2] = 0.0
    for t in range(T - 2, -1, -1):
        following = beta[t + 1] + log_probs[t + 1, ext]                        # (S,): state s' at frame t + 1
        b = following.copy()                                                    # stay in state s
        b[:-1] = np.logaddexp(b[:-1], following[1:])                            # go to s + 1
        b[:-2] = np.where(can_skip[2:], np.logaddexp(b[:-2], following[2:]), b[:-2])  # skip a blank to s + 2
        beta[t] = b
    return beta


def ctc_loss(logits, target, blank=BLANK):
    """CTC loss of one utterance and its gradient with respect to the scores (provided).

    logits: (T, C) raw scores, target: int array of L ids. Returns (loss, grad): loss = -log p(target | x) and
    grad, of shape (T, C), its gradient with respect to logits:

        grad[t, k] = y^t[k] - sum over the states s with ext[s] = k of gamma[t, s],
        gamma[t, s] = exp(alpha[t, s] + beta[t, s] - log p(target | x)),

    where gamma[t, s] is the probability that the path is in state s at frame t. The loss is infinite, and the
    gradient 0, when T frames are too few for the target.
    """
    log_probs = log_softmax(logits)
    alpha, beta = ctc_alpha(log_probs, target, blank), ctc_beta(log_probs, target, blank)
    ext = extend_with_blanks(target, blank)
    log_p = np.logaddexp(alpha[-1, -1], alpha[-1, -2]) if len(ext) > 1 else alpha[-1, -1]
    if not np.isfinite(log_p):
        return np.inf, np.zeros_like(logits)
    gamma = np.exp(alpha + beta - log_p)                # (T, S)
    occupancy = np.zeros_like(logits)                   # (T, C): gamma summed over the states of each symbol
    np.add.at(occupancy.T, ext, gamma.T)
    return -log_p, np.exp(log_probs) - occupancy


class CTCLoss(Module):
    """CTC loss of a batch, averaged over the utterances (provided).

    forward(logits, targets, input_lengths=None):
        logits:        (N, T, C) raw scores (the log-softmax is computed inside, as in CrossEntropyLoss);
        targets:       a list of N int arrays of symbol ids, without blanks;
        input_lengths: number of valid frames of each utterance, (N,) ints; the frames after them are padding
                       and get a gradient of 0. Default: all T frames.
    backward() returns the gradient of the loss with respect to logits, of shape (N, T, C).
    """

    def __init__(self, blank=BLANK):
        self.blank = blank
        self.cache = None

    def forward(self, logits, targets, input_lengths=None):
        N, T, _ = logits.shape
        lengths = np.full(N, T) if input_lengths is None else input_lengths
        grad = np.zeros_like(logits)
        total = 0.0
        for i in range(N):
            loss, grad[i, :lengths[i]] = ctc_loss(logits[i, :lengths[i]], targets[i], self.blank)
            total += loss
        self.cache = grad / N
        return total / N

    def backward(self):
        return self.cache
