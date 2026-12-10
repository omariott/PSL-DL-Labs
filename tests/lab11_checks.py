"""Checks for the functions and modules written inside the Lab 11 notebook.

pytest cannot see functions defined in notebook cells, so each check takes the student's
functions as arguments. The notebook calls them, for example:

    checks.ctc_collapse(ctc_collapse)

A check raises an AssertionError that says what is wrong, and prints a line when everything passes.
The functions are named check-style, not test_*, so pytest does not collect them.
"""

import numpy as np

from minitorch.utils import check_module


def _array(value, shape, name):
    assert value is not None, f"{name} returned None"
    value = np.asarray(value)
    assert value.shape == tuple(shape), f"{name} has shape {value.shape}, expected {tuple(shape)}"
    return value



# --- Part 2: decoding and error rates ---------------------------------------

def ctc_collapse(ctc_collapse):
    cases = [
        ([3, 3, 3, 0, 1, 0, 2, 2, 0, 2, 4, 4, 0, 5, 5, 0], [3, 1, 2, 2, 4, 5], "the lecture example"),
        ([1, 1, 1], [1], "repeats without a blank between them merge"),
        ([1, 0, 1], [1, 1], "a blank between two equal symbols keeps both"),
        ([0, 0, 0], [], "a path of blanks only gives an empty output"),
        ([], [], "an empty path"),
        ([2, 1, 2, 1], [2, 1, 2, 1], "no repeats, no blanks: unchanged"),
        ([0, 4, 0, 0, 4, 4, 7], [4, 4, 7], "repeated blanks"),
    ]
    for path, expected, what in cases:
        out = ctc_collapse(np.array(path, dtype=np.int64))
        assert out is not None, "ctc_collapse returned None"
        assert [int(k) for k in out] == expected, f"ctc_collapse({path}) gives {list(out)}, expected {expected} ({what})"
    assert [int(k) for k in ctc_collapse([3, 3, 5])] == [3, 5], "ctc_collapse must also accept a list"
    print("ctc_collapse: all checks passed")


def edit_distance(edit_distance):
    cases = [
        ("the cat sat on the mat".split(), "the bat sat on mat today".split(), 3, "the lecture example"),
        ("kitten", "sitting", 3, "two substitutions and one insertion"),
        ("speech", "speech", 0, "identical sequences"),
        ("", "abc", 3, "insertions only"),
        ("abc", "", 3, "deletions only"),
        ("abc", "xyz", 3, "substitutions only"),
        ("one two".split(), "one two three four five".split(), 3, "more errors than reference words"),
        ("abcd", "acbd", 2, "a swap costs two operations"),
    ]
    for ref, hyp, expected, what in cases:
        d = edit_distance(ref, hyp)
        assert d is not None, "edit_distance returned None"
        assert d == expected, f"edit_distance({ref!r}, {hyp!r}) = {d}, expected {expected} ({what})"
    print("edit_distance: all checks passed")


# --- Part 4: the CRNN modules ------------------------------------------------

def feature_map_to_sequence(FeatureMapToSequence):
    rng = np.random.default_rng(4)
    N, C, F, T = 2, 3, 4, 5
    x = rng.normal(size=(N, C, F, T))
    layer = FeatureMapToSequence()
    out = _array(layer(x), (N, T, C * F), "FeatureMapToSequence output for an input of shape (2, 3, 4, 5)")
    for t in range(T):
        assert np.allclose(out[:, t], x[:, :, :, t].reshape(N, C * F)), (
            f"FeatureMapToSequence: step {t} must hold column {t} of every channel, channel first "
            f"(move the time axis before reshaping)")
    _array(layer.backward(rng.normal(size=out.shape)), x.shape, "FeatureMapToSequence.backward")
    check_module(layer, x)
    print("FeatureMapToSequence: all checks passed")


def bidirectional(Bidirectional, LSTM):
    rng = np.random.default_rng(5)
    N, T, D, H = 2, 6, 3, 4
    layer = Bidirectional(LSTM, D, H)
    for p in layer.parameters():
        p.data[...] = rng.normal(size=p.shape) * 0.5
    x = rng.normal(size=(N, T, D))
    out = _array(layer(x), (N, T, 2 * H), "Bidirectional output for an input of shape (2, 6, 3) and hidden_size 4")
    assert np.allclose(out[:, :, :H], layer.forward_layer(x)), \
        "Bidirectional: the first hidden_size columns must be the hidden states of forward_layer"
    x_first = x.copy()
    x_first[:, 0] += 1.0                                       # change the first step only
    out_first = layer(x_first)
    assert np.allclose(out_first[:, 1:, H:], out[:, 1:, H:]), (
        "Bidirectional: the backward half at step t must only depend on x_t ... x_{T-1}; "
        "did you put its outputs back in the original order?")
    x_last = x.copy()
    x_last[:, -1] += 1.0                                       # change the last step only
    assert np.allclose(layer(x_last)[:, :-1, :H], out[:, :-1, :H]), \
        "Bidirectional: the forward half at step t must only depend on x_0 ... x_t"
    assert not np.allclose(layer(x_last)[:, 0, H:], out[:, 0, H:]), \
        "Bidirectional: the backward half at step 0 must depend on the last step"
    layer(x)
    _array(layer.backward(rng.normal(size=out.shape)), x.shape, "Bidirectional.backward")
    layer.zero_grad()
    check_module(layer, x)
    print("Bidirectional: all checks passed")
