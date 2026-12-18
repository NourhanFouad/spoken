import numpy as np
import pytest

from spoken.data import DEV_SPEAKER, TEST_SPEAKER, TRAIN_SPEAKERS, entries, load, split
from spoken.evaluate import macro_f1
from spoken.features import CEPSTRA, deltas, frames, mfcc, padded_frames, utterance_vector
from spoken.model import MLP, Majority, NearestCentroid, Softmax


def test_every_recording_parses():
    rows = entries()
    assert len(rows) == 3000
    assert {row["speaker"] for row in rows} == set(TRAIN_SPEAKERS) | {DEV_SPEAKER, TEST_SPEAKER}
    assert all(0 <= row["digit"] <= 9 for row in rows)


def test_split_is_by_speaker():
    train, dev, test = split(entries())
    assert {row["speaker"] for row in train} == set(TRAIN_SPEAKERS)
    assert {row["speaker"] for row in dev} == {DEV_SPEAKER}
    assert {row["speaker"] for row in test} == {TEST_SPEAKER}
    assert not ({row["speaker"] for row in train} & {row["speaker"] for row in test})


def test_audio_loads_at_eight_kilohertz():
    rate, samples = load(entries()[0]["path"])
    assert rate == 8000
    assert samples.dtype == np.float32
    assert samples.max() <= 1.0 and samples.min() >= -1.0


def test_mfcc_shape_and_normalisation():
    _, samples = load(entries()[0]["path"])
    cepstra = mfcc(samples)
    assert cepstra.shape[1] == CEPSTRA
    assert np.allclose(cepstra.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(cepstra.std(axis=0), 1.0, atol=1e-2)


def test_frames_and_deltas_shapes():
    _, samples = load(entries()[0]["path"])
    blocked = frames(samples)
    assert blocked.shape[1] == 200
    assert deltas(mfcc(samples)).shape == mfcc(samples).shape


def test_utterance_and_padded_vectors_are_fixed_size():
    _, samples = load(entries()[0]["path"])
    assert utterance_vector(samples).shape == (4 * CEPSTRA,)
    assert padded_frames(samples, count=40).shape == (40 * 2 * CEPSTRA,)


def test_models_learn_a_separable_problem():
    rng = np.random.default_rng(0)
    features = np.vstack([rng.normal(0, 0.1, (40, 8)), rng.normal(2, 0.1, (40, 8))]).astype(np.float32)
    labels = np.array([0] * 40 + [1] * 40)
    for model in (NearestCentroid(), Softmax(epochs=40), MLP(hidden=16, epochs=60)):
        model.fit(features, labels)
        assert (model.predict(features) == labels).mean() > 0.95
    majority = Majority().fit(features, labels)
    assert set(majority.predict(features)) == {0}


def test_macro_f1_on_hand_numbers():
    gold = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 1, 1])
    assert macro_f1(gold, predicted, labels=(0, 1)) == pytest.approx((2 * 1.0 * 0.5 / 1.5 + 0.8) / 2, abs=1e-4)
