"""Checks for the functions written inside the Lab 12 notebook.

pytest cannot see functions defined in notebook cells, so each check takes the student's
functions as arguments. The notebook calls them, for example:

    checks.extract_features(extract_features, model, info, preprocess)

A check raises an AssertionError that says what is wrong, and prints a line when everything passes.
The functions are named check-style, not test_*, so pytest does not collect them.
"""

import numpy as np


def _array(value, shape, name):
    assert value is not None, f"{name} returned None"
    value = np.asarray(value)
    assert value.shape == tuple(shape), f"{name} has shape {value.shape}, expected {tuple(shape)}"
    return value


def _pool_to_4x4(maps):
    N, C, H, W = maps.shape
    k = H // 4
    return maps.reshape(N, C, 4, k, 4, k).mean(axis=(3, 5)).reshape(N, -1)


# --- Part 2 ------------------------------------------------------------------

def extract_features(extract_features, model, info, preprocess):
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, size=(5, 3, 32, 32), dtype=np.uint8)
    feats = extract_features(model, x, info, batch_size=2)
    assert feats is not None and len(feats) == 3, "extract_features must return a list of 3 arrays, one per stage"
    h, expected = preprocess(x, info), []
    for k, layer in enumerate(model.layers[:info["stage_ends"][-1] + 1]):
        h = layer(h)
        if k in info["stage_ends"]:
            expected.append(_pool_to_4x4(h))
    for s, (f, e) in enumerate(zip(feats, expected)):
        _array(f, e.shape, f"stage {s + 1} of extract_features(model, 5 images)")
        assert np.allclose(f, e, atol=1e-4), (
            f"extract_features: stage {s + 1} differs from the expected features (did you preprocess the images, "
            f"take the output of the layer at index info['stage_ends'][{s}], average-pool it to 4 x 4 and flatten it?)")
    print("extract_features: all checks passed")


def train_probe(train_probe):
    rng = np.random.default_rng(2)
    centers = rng.normal(size=(10, 20)) * 3
    y = np.repeat(np.arange(10), 20)
    F = (centers[y] + rng.normal(size=(200, 20))) * 50 + 100           # far from mean 0 and std 1
    out = train_probe(F, y)
    assert out is not None and len(out) == 3, "train_probe must return (probe, mean, std)"
    probe, mean, std = out
    _array(mean, (20,), "mean"), _array(std, (20,), "std")
    assert np.allclose(mean, F.mean(axis=0)), "mean must be the mean of every feature over the training features"
    assert np.allclose(std, F.std(axis=0), rtol=1e-3, atol=1e-3), "std must be the standard deviation of every feature"
    scores = _array(probe((F - mean) / std), (200, 10), "probe on the standardized features")
    accuracy = (scores.argmax(axis=1) == y).mean()
    assert accuracy > 0.95, f"the probe gets {accuracy:.0%} on 10 well-separated classes: it should get almost all right"
    print("train_probe: all checks passed")


# --- Part 3 ------------------------------------------------------------------

def gap_features(gap_features):
    rng = np.random.default_rng(4)
    maps = rng.normal(size=(3, 5, 4, 4))
    F = maps.reshape(3, -1)                                             # features of a stage: (C, 4, 4) flattened
    out = _array(gap_features(F), (3, 5), "gap_features(features of 5 channels)")
    assert np.allclose(out, maps.mean(axis=(2, 3))), (
        "gap_features: feature c must be the average of channel c over its 4 x 4 positions "
        "(reshape the features to (N, C, 4, 4) first)")
    print("gap_features: all checks passed")


def nearest_neighbours(nearest_neighbours):
    rng = np.random.default_rng(3)
    F_train = rng.normal(size=(50, 8))
    queries = F_train[[4, 17]] * np.array([[2.0], [0.5]])               # same directions, other lengths
    out = _array(nearest_neighbours(F_train, queries, k=3), (2, 3), "nearest_neighbours(50 x 8, 2 queries, k=3)")
    assert out[0, 0] == 4 and out[1, 0] == 17, (
        "nearest_neighbours: a query that is a training vector times a positive number must have that vector first "
        "(compare directions: normalize the vectors)")
    sims = (F_train / np.linalg.norm(F_train, axis=1, keepdims=True)) @ (queries[0] / np.linalg.norm(queries[0]))
    assert list(out[0]) == list(np.argsort(-sims)[:3]), "nearest_neighbours: the k indices must be sorted, closest first"
    print("nearest_neighbours: all checks passed")
