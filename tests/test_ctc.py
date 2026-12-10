import itertools

import numpy as np

from minitorch.ctc import (CTCLoss, ctc_alpha, ctc_beta, ctc_collapse, ctc_greedy_decode, ctc_loss,
                           extend_with_blanks, log_softmax)
from minitorch.metrics import char_error_rate, edit_distance, word_error_rate
from minitorch.utils import numerical_gradient


def _collapse(path):
    # the collapse of CTC, written again here so that the tests of the provided functions do not depend on the
    # student's ctc_collapse
    out, previous = [], None
    for k in path:
        if k != previous and k != 0:
            out.append(k)
        previous = k
    return out


def _brute_log_p(log_probs, target):
    # log p(target | x) by listing all C ** T paths
    T, C = log_probs.shape
    total = -np.inf
    for path in itertools.product(range(C), repeat=T):
        if _collapse(path) == list(target):
            total = np.logaddexp(total, sum(log_probs[t, k] for t, k in enumerate(path)))
    return total


def _log_p(alpha):
    return np.logaddexp(alpha[-1, -1], alpha[-1, -2])


# --- collapse and greedy decoding ------------------------------------------

def test_ctc_collapse_lecture_example():
    # s s s - p - e e - e c c - h h -  ->  s p e e c h, with - = 0
    s, p, e, c, h = 1, 2, 3, 4, 5
    path = [s, s, s, 0, p, 0, e, e, 0, e, c, c, 0, h, h, 0]
    assert ctc_collapse(path) == [s, p, e, e, c, h]


def test_ctc_collapse_repeats_and_blanks():
    assert ctc_collapse([1, 1, 1]) == [1]
    assert ctc_collapse([1, 0, 1]) == [1, 1]
    assert ctc_collapse([0, 0]) == []
    assert ctc_collapse(np.array([2, 2, 0, 0, 3])) == [2, 3]


def test_ctc_collapse_returns_python_ints():
    out = ctc_collapse(np.array([1, 2, 2]))
    assert isinstance(out, list) and all(type(k) is int for k in out)


def test_ctc_greedy_decode():
    log_probs = np.log(np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.9, 0.05, 0.05], [0.1, 0.1, 0.8]]))
    assert ctc_greedy_decode(log_probs) == [1, 2]


# --- alpha, beta and the loss -----------------------------------------------

def test_extend_with_blanks():
    assert list(extend_with_blanks(np.array([3, 1, 20]))) == [0, 3, 0, 1, 0, 20, 0]


def test_ctc_alpha_shape_and_first_frame():
    rng = np.random.default_rng(0)
    log_probs = log_softmax(rng.normal(size=(5, 4)))
    alpha = ctc_alpha(log_probs, np.array([1, 2]))
    assert alpha.shape == (5, 5)
    assert np.isclose(alpha[0, 0], log_probs[0, 0]) and np.isclose(alpha[0, 1], log_probs[0, 1])
    assert np.all(np.isneginf(alpha[0, 2:])), "at frame 0 a path can only be in the first two states"


def test_ctc_alpha_lecture_toy_example():
    # T = 3 frames, target "a": six alignments (the lecture example)
    rng = np.random.default_rng(1)
    y = np.exp(log_softmax(rng.normal(size=(3, 3))))           # symbols: blank, a, b
    paths = ["a--", "-a-", "--a", "aa-", "-aa", "aaa"]
    expected = sum(np.prod([y[t, "-ab".index(c)] for t, c in enumerate(p)]) for p in paths)
    assert np.isclose(np.exp(_log_p(ctc_alpha(np.log(y), np.array([1])))), expected)


def test_ctc_alpha_matches_brute_force():
    rng = np.random.default_rng(2)
    for T, target in [(4, [1, 2]), (5, [1, 1]), (5, [2, 1, 2]), (4, [3, 3]), (6, [1, 2, 2]), (3, [2, 2])]:
        log_probs = log_softmax(rng.normal(size=(T, 4)))
        assert np.isclose(_log_p(ctc_alpha(log_probs, np.array(target))), _brute_log_p(log_probs, target)), \
            f"wrong log p for T = {T} and target {target}"


def test_ctc_alpha_too_few_frames_gives_probability_zero():
    log_probs = log_softmax(np.random.default_rng(3).normal(size=(2, 4)))
    assert np.isneginf(_log_p(ctc_alpha(log_probs, np.array([1, 1])))), "[1, 1] needs at least 3 frames"


def test_ctc_alpha_long_sequence_is_finite():
    # in log space, 300 frames are no problem (a product of 300 probabilities would underflow)
    log_probs = log_softmax(np.random.default_rng(4).normal(size=(300, 29)) * 3)
    target = np.random.default_rng(5).integers(1, 29, size=40)
    assert np.isfinite(_log_p(ctc_alpha(log_probs, target)))


def test_ctc_beta_last_frame():
    log_probs = log_softmax(np.random.default_rng(6).normal(size=(4, 4)))
    beta = ctc_beta(log_probs, np.array([1, 2]))
    assert beta.shape == (4, 5)
    assert np.allclose(beta[-1, -2:], 0) and np.all(np.isneginf(beta[-1, :-2]))


def test_ctc_alpha_beta_give_log_p_at_every_frame():
    rng = np.random.default_rng(7)
    for T, target in [(6, [1, 2, 2]), (8, [3, 1, 3]), (5, [2])]:
        log_probs = log_softmax(rng.normal(size=(T, 4)))
        alpha, beta = ctc_alpha(log_probs, np.array(target)), ctc_beta(log_probs, np.array(target))
        assert np.allclose(np.logaddexp.reduce(alpha + beta, axis=1), _log_p(alpha))


def test_ctc_beta_matches_brute_force_at_frame_0():
    # logaddexp over s of alpha[0, s] + beta[0, s] = log p, with alpha[0] known exactly
    rng = np.random.default_rng(8)
    for T, target in [(5, [1, 1]), (5, [2, 1, 2])]:
        log_probs = log_softmax(rng.normal(size=(T, 4)))
        beta = ctc_beta(log_probs, np.array(target))
        first = np.logaddexp(log_probs[0, 0] + beta[0, 0], log_probs[0, target[0]] + beta[0, 1])
        assert np.isclose(first, _brute_log_p(log_probs, target))


def test_ctc_loss_gradient():
    rng = np.random.default_rng(9)
    for T, target in [(6, [1, 2, 2]), (7, [3, 3, 1])]:
        logits = rng.normal(size=(T, 5))
        loss, grad = ctc_loss(logits, np.array(target))
        assert np.isclose(loss, -_brute_log_p(log_softmax(logits), target))
        numerical = numerical_gradient(lambda z: ctc_loss(z, np.array(target))[0], logits)
        assert np.allclose(grad, numerical, atol=1e-6)


def test_ctc_loss_module_with_lengths():
    rng = np.random.default_rng(10)
    logits = rng.normal(size=(3, 7, 5))
    targets = [np.array([1]), np.array([2, 3]), np.array([1, 1])]
    lengths = np.array([7, 4, 6])
    loss_fn = CTCLoss()
    loss = loss_fn(logits, targets, lengths)
    expected = np.mean([ctc_loss(logits[i, :lengths[i]], targets[i])[0] for i in range(3)])
    assert np.isclose(loss, expected)
    grad = loss_fn.backward()
    assert grad.shape == logits.shape and np.allclose(grad[1, 4:], 0), "padding frames get no gradient"
    assert np.allclose(grad, numerical_gradient(lambda z: loss_fn(z, targets, lengths), logits), atol=1e-6)


# --- error rates -------------------------------------------------------------

def test_edit_distance_lecture_example():
    ref, hyp = "the cat sat on the mat".split(), "the bat sat on mat today".split()
    assert edit_distance(ref, hyp) == 3                        # one substitution, one deletion, one insertion


def test_edit_distance_cases():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3 and edit_distance("abc", "") == 3
    assert edit_distance("speech", "speech") == 0
    assert edit_distance("abcd", "acbd") == 2
    assert edit_distance(["one"], ["one", "two", "three"]) == 2


def test_edit_distance_is_symmetric():
    rng = np.random.default_rng(11)
    for _ in range(20):
        a, b = list(rng.integers(0, 3, size=rng.integers(0, 6))), list(rng.integers(0, 3, size=rng.integers(0, 6)))
        assert edit_distance(a, b) == edit_distance(b, a)


def test_word_and_char_error_rates():
    assert np.isclose(word_error_rate(["the cat sat on the mat"], ["the bat sat on mat today"]), 0.5)
    assert np.isclose(word_error_rate(["one"], ["one two three"]), 2.0), "WER can exceed 100%"
    assert np.isclose(char_error_rate(["six eight", "two"], ["six sight", "two"]), 1 / 12)
