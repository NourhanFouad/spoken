"""MFCCs in numpy: the standard front end for small speech models.

Everything is written out rather than imported so the pipeline is inspectable:
pre-emphasis, 25 ms frames with a 10 ms hop, Hamming window, 256-point FFT,
26 mel filters, log, DCT-II to 13 cepstra, then per-utterance mean and variance
normalisation.
"""

import numpy as np

SAMPLE_RATE = 8000
FRAME = 200        # 25 ms
HOP = 80           # 10 ms
FFT = 256
MEL_FILTERS = 26
CEPSTRA = 13


def _mel(count, low=20.0, high=4000.0):
    def to_mel(frequency):
        return 2595.0 * np.log10(1.0 + frequency / 700.0)

    def to_hz(mel):
        return 700.0 * (10 ** (mel / 2595.0) - 1.0)

    points = np.linspace(to_mel(low), to_mel(high), count + 2)
    hertz = to_hz(points)
    bins = np.floor((FFT + 1) * hertz / SAMPLE_RATE).astype(int)
    filters = np.zeros((count, FFT // 2 + 1), dtype=np.float32)
    for index in range(count):
        left, middle, right = bins[index], bins[index + 1], bins[index + 2]
        if middle == left:
            middle = left + 1
        if right == middle:
            right = middle + 1
        filters[index, left:middle] = np.linspace(0, 1, middle - left)
        filters[index, middle:right] = np.linspace(1, 0, right - middle)
    return filters


FILTERS = _mel(MEL_FILTERS)
WINDOW = np.hamming(FRAME).astype(np.float32)
DCT = np.cos(np.pi / MEL_FILTERS * (np.arange(MEL_FILTERS) + 0.5)[None, :]
             * np.arange(CEPSTRA)[:, None]).astype(np.float32)


def frames(samples):
    if len(samples) < FRAME:
        samples = np.pad(samples, (0, FRAME - len(samples)))
    count = 1 + (len(samples) - FRAME) // HOP
    return np.stack([samples[i * HOP:i * HOP + FRAME] for i in range(count)])


def mfcc(samples):
    """(frames, 13) cepstra with cepstral mean and variance normalisation."""
    signal = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])       # pre-emphasis
    blocked = frames(signal) * WINDOW
    spectrum = np.abs(np.fft.rfft(blocked, n=FFT, axis=1)) ** 2
    mel = np.log(spectrum @ FILTERS.T + 1e-10)
    cepstra = mel @ DCT.T
    mean = cepstra.mean(axis=0)
    deviation = cepstra.std(axis=0) + 1e-6
    return (cepstra - mean) / deviation


def deltas(cepstra):
    padded = np.pad(cepstra, ((2, 2), (0, 0)), mode="edge")
    return (padded[4:] - padded[:-4]) / 2.0


def utterance_vector(samples):
    """Mean and deviation of the cepstra and their deltas: a fixed-size summary."""
    cepstra = mfcc(samples)
    delta = deltas(cepstra)
    return np.concatenate([cepstra.mean(axis=0), cepstra.std(axis=0),
                           delta.mean(axis=0), delta.std(axis=0)]).astype(np.float32)


def padded_frames(samples, count=40):
    """The same utterance as a fixed number of frames, for a frame-level model."""
    cepstra = mfcc(samples)
    delta = deltas(cepstra)
    features = np.hstack([cepstra, delta])
    if len(features) >= count:
        start = (len(features) - count) // 2
        return features[start:start + count].reshape(-1).astype(np.float32)
    pad = np.zeros((count - len(features), features.shape[1]), dtype=np.float32)
    return np.vstack([features, pad]).reshape(-1).astype(np.float32)
