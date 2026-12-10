"""
minitorch.metrics
=================

Error rates of a speech recognizer: the hypothesis (the output of the model) is aligned with the reference
(the true transcript) by a minimum edit distance, and the substitutions S, deletions D and insertions I are
counted. The word error rate is WER = (S + D + I) / N, with N the number of reference words; the character
error rate (CER) is the same formula on characters.
"""

import numpy as np


def edit_distance(ref, hyp):
    """Minimum number of substitutions, deletions and insertions that turn the sequence ref into hyp.

    ref and hyp are sequences of any items that can be compared with ==: lists of words, or strings (then the
    items are characters). Dynamic programming: D[i, j] is the distance between the first i items of ref and
    the first j items of hyp, D[i, 0] = i, D[0, j] = j, and

        D[i, j] = min(D[i-1, j] + 1,                            deletion of ref[i-1]
                      D[i, j-1] + 1,                            insertion of hyp[j-1]
                      D[i-1, j-1] + (ref[i-1] != hyp[j-1]))     match or substitution

    Returns D[len(ref), len(hyp)], an int.
    """
    ...


def word_error_rate(refs, hyps):
    """WER of a list of hypotheses against a list of references, both lists of strings (provided).

    The edit distances between the lists of words are summed over the utterances and divided by the total
    number of reference words.
    """
    errors = sum(edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps))
    return errors / sum(len(r.split()) for r in refs)


def char_error_rate(refs, hyps):
    """CER: the same as word_error_rate on the characters of the strings, spaces included (provided)."""
    errors = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    return errors / sum(len(r) for r in refs)
