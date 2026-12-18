"""Free Spoken Digit Dataset (CC BY-SA 4.0): 3000 recordings, 6 speakers, 8 kHz.

Files are named {digit}_{speaker}_{index}.wav. Splits are by speaker, never by
recording, so the test speakers are people the model has never heard.
"""

import pathlib
import re

import numpy as np
from scipy.io import wavfile

NAME = re.compile(r"^(?P<digit>\d)_(?P<speaker>[a-z]+)_(?P<index>\d+)\.wav$")
TRAIN_SPEAKERS = ("george", "jackson", "lucas", "nicolas")
DEV_SPEAKER = "theo"
TEST_SPEAKER = "yweweler"


def entries(root="."):
    folder = pathlib.Path(root) / "data" / "recordings"
    rows = []
    for path in sorted(folder.glob("*.wav")):
        match = NAME.match(path.name)
        if not match:
            continue
        rows.append({"path": str(path), "digit": int(match.group("digit")),
                     "speaker": match.group("speaker"), "index": int(match.group("index"))})
    return rows


def load(path):
    """16-bit PCM as float32 in [-1, 1]."""
    rate, samples = wavfile.read(path)
    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / 32768.0
    return rate, samples.astype(np.float32)


def split(rows):
    train = [row for row in rows if row["speaker"] in TRAIN_SPEAKERS]
    dev = [row for row in rows if row["speaker"] == DEV_SPEAKER]
    test = [row for row in rows if row["speaker"] == TEST_SPEAKER]
    return train, dev, test


def speakers(rows):
    return sorted({row["speaker"] for row in rows})
