"""Data loading (provided)."""

import calendar
from pathlib import Path

import numpy as np

EMNIST_PATH = Path(__file__).resolve().parent.parent / "data" / "emnist.npz"
NAMES_PATH = Path(__file__).resolve().parent.parent / "data" / "names.txt"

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
