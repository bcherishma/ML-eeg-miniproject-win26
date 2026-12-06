from pathlib import Path

import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf

DATA_DIR = Path("data/MNE-eegbci-data/files/eegmmidb/1.0.0")


def load_epochs(subject=1, runs=(6, 10, 14), l_freq=8.0, h_freq=30.0):
    subj = f"S{subject:03d}"
    raws = [read_raw_edf(DATA_DIR / subj / f"{subj}R{r:02d}.edf", preload=True, verbose=False)
            for r in runs]
    raw = concatenate_raws(raws)
    eegbci.standardize(raw)
    raw.filter(l_freq, h_freq, verbose=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    epochs = mne.Epochs(
        raw, events,
        event_id=dict(fists=event_id["T1"], feet=event_id["T2"]),
        tmin=0.0, tmax=3.99375,
        baseline=None, preload=True, verbose=False,
    )
    return epochs


def load_subject(subject, runs=(6, 10, 14), l_freq=8.0, h_freq=30.0):
    epochs = load_epochs(subject, runs, l_freq, h_freq)
    X = epochs.get_data()                                               # (n_trials, 64, 640)
    y = (epochs.events[:, -1] == epochs.event_id["feet"]).astype(int)   # fists=0, feet=1
    return X, y