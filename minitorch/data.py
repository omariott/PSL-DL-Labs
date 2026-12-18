"""Data loading (provided)."""

import calendar
from pathlib import Path

import numpy as np

EMNIST_PATH = Path(__file__).resolve().parent.parent / "data" / "emnist.npz"
NAMES_PATH = Path(__file__).resolve().parent.parent / "data" / "names.txt"
FSDD_PATH = Path(__file__).resolve().parent.parent / "data" / "fsdd.npz"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FSDD_SAMPLE_RATE = 8000
DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
SPEECH_CHARS = "-abcdefghijklmnopqrstuvwxyz '"      # symbol id = index in the string; id 0 ('-') is the CTC blank

DATES_SRC_CHARS = " abcdefghijklmnopqrstuvwxyz0123456789,-/"    # character id = index in the string
DATES_TGT_CHARS = "0123456789-"
DATES_SRC_LEN = 19

DATETIMES_SRC_CHARS = " abcdefghijklmnopqrstuvwxyz0123456789,-/:"  # character id = index in the string
DATETIMES_TGT_CHARS = "0123456789-: "
DATETIMES_SRC_LEN = 42


def load_emnist(path=EMNIST_PATH):
    """Load EMNIST letters from an .npz file.

    Returns ((x_train, y_train), (x_test, y_test)): images as uint8 arrays of shape (N, 28, 28)
    with values in [0, 255], labels as int64 arrays of shape (N,) with values in 0..25 (a..z).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: put emnist.npz in the data/ folder of the repository.")
    with np.load(path) as f:
        return ((f["x_train"], f["y_train"].astype(np.int64)),
                (f["x_test"], f["y_test"].astype(np.int64)))


def load_names(path=NAMES_PATH):
    """Load the list of first names, one lowercase name per line of a text file.

    Returns a list of strings made of the letters a..z, in the order of the file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: put names.txt in the data/ folder of the repository.")
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]


def _ordinal(d):
    return str(d) + ("th" if 10 <= d % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th"))


_DATE_FORMATS = [
    lambda y, m, d: f"{_MONTHS[m - 1]} {d}, {y}",           # march 5, 2021
    lambda y, m, d: f"{d} {_MONTHS[m - 1]} {y}",            # 5 march 2021
    lambda y, m, d: f"{_MONTHS[m - 1][:3]} {d} {y}",        # mar 5 2021
    lambda y, m, d: f"{d:02d}-{_MONTHS[m - 1][:3]}-{y}",    # 05-mar-2021
    lambda y, m, d: f"{y} {_MONTHS[m - 1]} {d}",            # 2021 march 5
    lambda y, m, d: f"{_ordinal(d)} {_MONTHS[m - 1]} {y}",  # 5th march 2021
    lambda y, m, d: f"{d:02d}/{m:02d}/{y}",                 # 05/03/2021 (day first)
]


def make_dates(n, seed=0):
    """Generate n random dates between 1950 and 2030, each written in one of seven human formats.

    Returns (src, tgt): the dates as written ('march 5, 2021', '5th march 2021', '05-mar-2021', ...) padded
    on the left with spaces to DATES_SRC_LEN characters, and the same dates in ISO format ('2021-03-05'),
    as int64 arrays of character ids, of shapes (n, DATES_SRC_LEN) and (n, 10). The id of a character is its
    index in DATES_SRC_CHARS (source) or DATES_TGT_CHARS (target).
    """
    rs = np.random.RandomState(seed)
    src = np.zeros((n, DATES_SRC_LEN), dtype=np.int64)
    tgt = np.zeros((n, 10), dtype=np.int64)
    for i in range(n):
        y, m = rs.randint(1950, 2031), rs.randint(1, 13)
        d = rs.randint(1, calendar.monthrange(y, m)[1] + 1)
        text = _DATE_FORMATS[rs.randint(len(_DATE_FORMATS))](y, m, d).rjust(DATES_SRC_LEN)
        src[i] = [DATES_SRC_CHARS.index(c) for c in text]
        tgt[i] = [DATES_TGT_CHARS.index(c) for c in f"{y}-{m:02d}-{d:02d}"]
    return src, tgt


class DataLoader:
    """Iterate over (x, y) mini-batches of two arrays with the same first dimension.

    batch_size: number of samples per batch (the last batch can be smaller).
    shuffle:    draw a new random order at the start of every iteration (np.random).
    transform:  optional callable applied to every batch of x (not to y).
    """

    def __init__(self, x, y, batch_size=64, shuffle=False, transform=None):
        assert len(x) == len(y)
        self.x, self.y = x, y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.transform = transform

    def __len__(self):
        return (len(self.x) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.x)
        order = np.random.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            xb, yb = self.x[idx], self.y[idx]
            if self.transform is not None:
                xb = self.transform(xb)
            yield xb, yb

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

_TIME_FORMATS = [
    lambda h, mi: f"{h:02d}:{mi:02d}",                                         # 14:30
    lambda h, mi: f"{h % 12 or 12}:{mi:02d} {'am' if h < 12 else 'pm'}",      # 2:30 pm
    lambda h, mi: f"{h % 12 or 12}:{mi:02d}{'am' if h < 12 else 'pm'}",       # 2:30pm
]

_DATETIME_LAYOUTS = [
    lambda date, time: f"{date} at {time}",                                   # march 5, 2021 at 2:30 pm
    lambda date, time: f"{date}, {time}",                                     # 05/03/2021, 14:30
    lambda date, time: f"{time}, {date}",                                     # 2:30pm, 5th march 2021
]


def make_datetimes(n, seed=0):
    """Generate n random dates and times between 1950 and 2030, written as people write them.

    A date in one of the seven formats of make_dates, preceded by the day of the week half of the time,
    and a time in one of three formats ('14:30', '2:30 pm', '2:30pm'), before or after the date:
    'friday, march 5, 2021 at 2:30 pm', '2:30pm, 05-mar-2021', ...

    Returns (src, tgt): the texts padded on the left with spaces to DATETIMES_SRC_LEN characters, and the
    same date and time in ISO format ('2021-03-05 14:30'), as int64 arrays of character ids of shapes
    (n, DATETIMES_SRC_LEN) and (n, 16). The id of a character is its index in DATETIMES_SRC_CHARS (source)
    or DATETIMES_TGT_CHARS (target).
    """
    rs = np.random.RandomState(seed)
    src = np.zeros((n, DATETIMES_SRC_LEN), dtype=np.int64)
    tgt = np.zeros((n, 16), dtype=np.int64)
    for i in range(n):
        y, m = rs.randint(1950, 2031), rs.randint(1, 13)
        d = rs.randint(1, calendar.monthrange(y, m)[1] + 1)
        h, mi = rs.randint(24), rs.randint(60)
        date = _DATE_FORMATS[rs.randint(len(_DATE_FORMATS))](y, m, d)
        if rs.rand() < 0.5:
            date = f"{_WEEKDAYS[calendar.weekday(y, m, d)]}, {date}"
        time = _TIME_FORMATS[rs.randint(len(_TIME_FORMATS))](h, mi)
        text = _DATETIME_LAYOUTS[rs.randint(len(_DATETIME_LAYOUTS))](date, time).rjust(DATETIMES_SRC_LEN)
        src[i] = [DATETIMES_SRC_CHARS.index(c) for c in text]
        tgt[i] = [DATETIMES_TGT_CHARS.index(c) for c in f"{y}-{m:02d}-{d:02d} {h:02d}:{mi:02d}"]
    return src, tgt


def load_fsdd(path=FSDD_PATH):
    """Load the Free Spoken Digit Dataset (FSDD): 3,000 recordings of the digits 0 to 9 spoken in English.

    Six speakers each say every digit 50 times; the recordings are mono, at 8 kHz, and trimmed so that they
    contain little silence. FSDD is by Zohar Jackson and contributors (github.com/Jakobovski/free-spoken-digit-dataset),
    under the Creative Commons Attribution-ShareAlike 4.0 licence; data/fsdd.npz holds the same recordings, packed
    into one file.

    Returns a dict with:
        'waves':         list of 3000 float arrays, the recordings, with values in [-1, 1];
        'digits':        (3000,) int64, the digit spoken;
        'speakers':      (3000,) int64, the speaker, an index into 'speaker_names';
        'index':         (3000,) int64, the number of the recording, 0 to 49, for its digit and speaker;
        'speaker_names': list of the 6 speaker names;
        'sample_rate':   8000.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: put fsdd.npz in the data/ folder of the repository.")
    with np.load(path) as f:
        audio = f["audio"].astype(np.float32) / 32768.0
        offsets = f["offsets"]
        return {"waves": [audio[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)],
                "digits": f["digits"], "speakers": f["speakers"], "index": f["index"],
                "speaker_names": [str(s) for s in f["speaker_names"]], "sample_rate": int(f["sample_rate"])}


def make_digit_sequences(n, split="train", max_digits=5, seed=0, path=FSDD_PATH):
    """Generate n utterances of 1 to max_digits digits said in a row by one speaker, like phone numbers.

    Each utterance joins recordings of FSDD from the same speaker, with a random number of digits, random
    digits, a random loudness, short pauses of random length between the digits (sometimes none) and
    a little background noise. split='train' only uses the recordings numbered 5 to 49 and split='test' those
    numbered 0 to 4: the official split of FSDD, so the test utterances are made of recordings never heard
    in training (by the same six speakers).

    Returns (waves, texts): a list of n float32 waveforms at 8 kHz, and their transcripts, strings such as
    'four one seven'.
    """
    data = load_fsdd(path)
    numbers = range(5, 50) if split == "train" else range(0, 5)
    by_key = {}                                         # (speaker, digit) -> indices of the recordings of the split
    for i, (d, s, k) in enumerate(zip(data["digits"], data["speakers"], data["index"])):
        if k in numbers:
            by_key.setdefault((s, d), []).append(i)
    rs = np.random.RandomState(seed)
    sr = data["sample_rate"]
    waves, texts = [], []
    for _ in range(n):
        speaker = rs.randint(len(data["speaker_names"]))
        digits = rs.randint(10, size=rs.randint(1, max_digits + 1))
        gain = rs.uniform(0.2, 0.8)
        pieces = [np.zeros(int(rs.uniform(0.1, 0.3) * sr))]                     # silence before
        for j, d in enumerate(digits):
            if j > 0:
                pieces.append(np.zeros(int(rs.uniform(0.0, 0.25) * sr)))        # pause, sometimes very short
            w = data["waves"][by_key[(speaker, d)][rs.randint(len(by_key[(speaker, d)]))]]
            pieces.append(w / np.abs(w).max() * gain * rs.uniform(0.8, 1.2))
        pieces.append(np.zeros(int(rs.uniform(0.1, 0.3) * sr)))                 # silence after
        wave = np.concatenate(pieces)
        wave += rs.uniform(0.001, 0.004) * rs.standard_normal(len(wave))        # background noise
        waves.append(wave.astype(np.float32))
        texts.append(" ".join(DIGIT_WORDS[d] for d in digits))
    return waves, texts


TRANSFER_DATASETS = {
    "cifar10": "CIFAR-10: photos of 10 classes of objects and animals (Krizhevsky, 2009)",
    "svhn": "SVHN: house numbers from Google Street View, the digit at the center of the image (Netzer et al., 2011)",
    "eurosat": "EuroSAT: Sentinel-2 satellite views of 10 kinds of land use, downsampled to 32 x 32 (Helber et al., 2019)",
}


def load_transfer_dataset(name, data_dir=DATA_DIR):
    """Load one of the target datasets of Lab 12: 'cifar10', 'svhn' or 'eurosat'.

    Each holds 500 training and 200 test images of each of its 10 classes, drawn at random from the
    original dataset. Returns ((x_train, y_train), (x_test, y_test), classes): images as uint8 arrays of shape
    (N, 3, 32, 32), labels as int64 arrays of shape (N,) with values in 0..9, and the list of class names.
    """
    path = Path(data_dir) / f"{name}.npz"
    if name not in TRANSFER_DATASETS:
        raise ValueError(f"unknown dataset {name!r}: choose one of {list(TRANSFER_DATASETS)}")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: put {name}.npz in the data/ folder of the repository.")
    with np.load(path) as f:
        return ((f["x_train"], f["y_train"].astype(np.int64)), (f["x_test"], f["y_test"].astype(np.int64)),
                [str(c) for c in f["classes"]])


def load_tiny_imagenet_val(data_dir=DATA_DIR):
    """Load 2,000 validation images of Tiny ImageNet at 32 x 32, never seen by the pretrained ResNet.

    Returns (x, y, classes): uint8 images (N, 3, 32, 32), int64 labels in 0..199, and the 200 class names.
    """
    path = Path(data_dir) / "tiny_imagenet_val.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: put tiny_imagenet_val.npz in the data/ folder of the repository.")
    with np.load(path) as f:
        return f["x_test"], f["y_test"].astype(np.int64), [str(c) for c in f["classes"]]
