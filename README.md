# spoken | أرقام — speaker-independent spoken digit recognition

Recognises the digits zero to nine from audio, with the test speakers never heard
during training. MFCC front end and models written in numpy and scipy, trained on
the **Free Spoken Digit Dataset** (CC BY-SA 4.0, 3,000 recordings, 8 kHz).

| model (test speaker, one pass) | test accuracy | test macro-F1 | dev accuracy |
|---|---|---|---|
| **MLP, 128 hidden units, on 40 frames** | **0.688** | **0.682** | 0.592 |
| softmax on the same frames | 0.528 | 0.519 | 0.504 |
| softmax on utterance statistics | 0.398 | 0.375 | 0.574 |
| nearest centroid | 0.394 | 0.380 | 0.540 |
| majority class | 0.100 | 0.018 | 0.100 |

Trained on four speakers (2,000 recordings), the model was chosen on a fifth
speaker (`theo`, 500 recordings), and the sixth speaker (`yweweler`, 500
recordings) was scored once. Per digit on the test speaker: 0 and 1 are strong
(0.94, 0.92), 4 is the weak one (0.34), and 2, 6, 7, 8 sit between 0.48 and 0.62.

## How it works

1. **Front end:** pre-emphasis, 25 ms frames with a 10 ms hop, Hamming window,
   256-point FFT, 26 mel filters between 20 Hz and 4 kHz, log, DCT-II to 13
   cepstra, cepstral mean and variance normalisation per utterance, plus deltas.
   The mel filterbank and the DCT are built in `spoken/features.py`, not imported.
2. **Two representations:** the mean and deviation of the cepstra and deltas
   (52 numbers per recording), and a fixed window of 40 frames (1,040 numbers).
3. **Models:** nearest centroid, softmax regression, and a one-hidden-layer MLP
   with ReLU, all trained with mini-batch SGD in numpy.
4. **The split is by speaker, not by recording.** That is the difference between a
   number that means something and a number that mostly measures memorised voices.

## What it fails at

- **Speaker independence costs a lot.** The same MLP gets far higher accuracy if
  recordings from one speaker appear in both train and test; this evaluation
  refuses that shortcut, which is why the headline is 0.688 and not 0.95.
- **Digit 4 is confused with 6 and 9** (0.34 accuracy). Short, plosive-heavy digits
  at 8 kHz lose the cues that separate them.
- **No augmentation.** Time shifts, gain changes and speed perturbation would help
  and are not implemented.
- **Small data.** 2,000 training recordings from four speakers, one hidden layer,
  no recurrent or convolutional structure, and no pretrained speech model.
- **Dev and test disagree** (0.592 against 0.688): with 500 recordings per speaker
  the speaker effect is larger than the model differences, so the ranking of the
  middle models is not stable.

## Data

Free Spoken Digit Dataset, versioned on Zenodo, CC BY-SA 4.0. 3,000 recordings by
six speakers. The 16 MB of audio is fetched rather than committed:
`python3 data/fetch.py`.

## Run it

```
pip install numpy scipy pytest
python3 data/fetch.py           # 16 MB of recordings
python3 -m spoken.evaluate      # about 5 s, writes results.json
python3 -m pytest -q            # 8 tests
```

## Layout

- `spoken/data.py` — filename parsing, WAV loading, speaker splits.
- `spoken/features.py` — MFCC, deltas, utterance statistics, fixed frame windows.
- `spoken/model.py` — majority class, nearest centroid, softmax, one-hidden-layer MLP.
- `spoken/evaluate.py` — dev speaker chooses the model, test speaker scored once.
- `tests/test_spoken.py` — dataset integrity, speaker splits, MFCC shapes and normalisation, a separable-problem learning check, metric maths.
