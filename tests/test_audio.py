import numpy as np

from minitorch.utils import hz_to_mel, log_mel_spectrogram, mel_filterbank, mel_to_hz, power_spectrogram


def _slow_power_spectrogram(x, n_fft, win_length, hop_length):
    # one frame at a time, with the DFT written as a sum
    n = np.arange(win_length)
    basis = np.exp(-2j * np.pi * np.arange(n_fft // 2 + 1)[:, None] * n / n_fft)
    T = 1 + (len(x) - win_length) // hop_length
    return np.array([np.abs(basis @ (x[t * hop_length:t * hop_length + win_length] * np.hanning(win_length))) ** 2
                     for t in range(T)])


# --- mel scale and filterbank -----------------------------------------------

def test_mel_scale_round_trip():
    f = np.array([0.0, 100.0, 1000.0, 4000.0])
    assert np.allclose(mel_to_hz(hz_to_mel(f)), f)
    assert np.isclose(hz_to_mel(700.0), 2595 * np.log10(2))


def test_mel_filterbank_shape_and_peaks():
    H = mel_filterbank(40, 256, 8000)
    assert H.shape == (40, 129)
    assert np.all(H >= 0) and np.all(H.max(axis=1) <= 1)
    assert np.all(H.sum(axis=1) > 0), "every filter covers at least one bin"
    centres = np.argmax(H, axis=1)
    assert np.all(np.diff(centres) >= 0), "the filters are in increasing order of frequency"


def test_mel_filters_are_wider_at_high_frequencies():
    H = mel_filterbank(40, 256, 8000)
    widths = (H > 0).sum(axis=1)
    assert widths[-1] > 3 * widths[0]


# --- power spectrogram -----------------------------------------------------

def test_power_spectrogram_shape():
    x = np.random.default_rng(0).normal(size=1000)
    assert power_spectrogram(x).shape == (1 + (1000 - 200) // 80, 129)
    assert power_spectrogram(x, n_fft=64, win_length=50, hop_length=20).shape == (1 + (1000 - 50) // 20, 33)


def test_power_spectrogram_values():
    x = np.random.default_rng(1).normal(size=1039)
    for n_fft, win, hop in [(256, 200, 80), (64, 50, 20)]:
        assert np.allclose(power_spectrogram(x, n_fft, win, hop), _slow_power_spectrogram(x, n_fft, win, hop))


def test_power_spectrogram_of_a_tone_peaks_at_its_frequency():
    sr = 8000
    for f in (500, 1000, 2500):
        tone = np.sin(2 * np.pi * f * np.arange(sr) / sr)
        P = power_spectrogram(tone)
        assert np.all(np.argmax(P, axis=1) == round(f * 256 / sr)), f"a {f} Hz tone peaks in the wrong bin"


def test_power_spectrogram_drops_the_incomplete_last_frame():
    x = np.ones(200 + 80 + 79)
    assert len(power_spectrogram(x)) == 2


# --- log-mel spectrogram ---------------------------------------------------

def test_log_mel_spectrogram_shape_and_values():
    x = np.random.default_rng(2).normal(size=4000) * 0.1
    S = log_mel_spectrogram(x)
    assert S.shape == (1 + (4000 - 200) // 80, 40)
    assert np.allclose(S, np.log(1e-6 + power_spectrogram(x) @ mel_filterbank(40, 256, 8000).T))


def test_log_mel_spectrogram_arguments():
    x = np.random.default_rng(3).normal(size=3000)
    S = log_mel_spectrogram(x, n_mels=20, eps=1e-3)
    assert S.shape == (1 + (3000 - 200) // 80, 20)
    assert np.allclose(S, np.log(1e-3 + power_spectrogram(x) @ mel_filterbank(20, 256, 8000).T))


def test_log_mel_spectrogram_of_silence_is_finite():
    S = log_mel_spectrogram(np.zeros(1000))
    assert np.all(np.isfinite(S)) and np.allclose(S, np.log(1e-6))


def test_log_mel_loudness_is_an_offset():
    # multiplying the waveform by a gain adds log(gain ** 2) to every entry, where the signal is far above eps
    x = np.random.default_rng(4).normal(size=2000)
    assert np.allclose(log_mel_spectrogram(3 * x), log_mel_spectrogram(x) + np.log(9), atol=1e-4)
