# EEG Motor Imagery Classification: EEGNet vs. Shallow ConvNet

Mini project for *Advanced Machine Learning*, Winter Term 2026/27 (Cognitive Systems Lab, University of Bremen).

We classify **imagined both-fists vs. imagined both-feet movement** from raw EEG (EEGMMIDB dataset, PhysioNet, "Task 4") and compare two compact CNNs, **EEGNet** and **Shallow ConvNet**, across 10 participants.

## Team 
Phalguni Savale
Cherishma Bodapati
Swara Joshi

## Task and setup

| Item | Value |
|---|---|
| Dataset | EEGMMIDB (64 channels, 160 Hz), loaded with `mne.datasets.eegbci` |
| Task | Imagined both fists (T1, label 0) vs. both feet (T2, label 1) |
| Runs | 6, 10, 14 |
| Participants | Subjects 1 to 10, **each trained and tested separately** |
| Trials | About 45 per subject (about 21 fists, 24 feet) |
| Preprocessing | Band-pass 8 to 30 Hz (mu + beta), epochs 0 to 3.99375 s = 640 samples |
| Input shape | `(trials, 64 channels, 640 samples)` |
| Normalization | Per-channel standardization, statistics from the training data only |
| Evaluation | Stratified 5-fold cross-validation, 3 seeds (0, 1, 2) |
| Validation | 20% of each training fold (stratified) for early stopping |

Both models use the same loader (`data_utils.py`), the same folds (`splits.py`), the same training loop (`train.py`), and the same seeds, so that only the architecture differs.

## Models

| | EEGNet | Shallow ConvNet |
|---|---|---|
| File | `eegnet.py` | `shallow_convnet.py` |
| Trainable parameters | 2,898 | TODO |
| Key settings | F1=8, D=2, temporal kernel 80, separable kernel 16, dropout 0.5 | TODO |

Training (shared): Adam, lr 1e-3, batch size 16, max 200 epochs, early stopping on validation loss (patience 25), best validation weights restored before testing. EEGNet also uses the max-norm constraints from the paper. Hyperparameter tuning: TODO (describe the grid and the selection rule, which must be validation loss, never test accuracy).

## Project structure

| File / folder | Purpose |
|---|---|
| `01_load_data.py` | Downloads the EDF files (runs 6, 10, 14) into `data/` |
| `02_explore_data.py` | Prints recording info and event counts |
| `03_check_epochs.py`, `04_check_subjects.py`, `05_check_splits.py` | Sanity checks for epochs, subjects and splits |
| `data_utils.py` | Loading, filtering, epoching, labels |
| `splits.py` | Stratified folds, train-only normalization, validation split |
| `train.py` | Shared training loop and cross-validation runner |
| `eegnet.py`, `shallow_convnet.py` | The two architectures |
| `run_eegnet.py`, `run_shallow.py` | Run the experiments |
| `tune_shallow.py` | Hyperparameter tuning (Shallow ConvNet) |
| `results.py` | Writes predictions and learning histories to CSV |
| `evaluate.py` | Statistics and plots |
| `results/` | `predictions_<model>.csv`, `history_<model>.csv`, `subject_accuracy.csv`, `plots/` |
| `requirements.txt` | Python packages |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the project root, because paths like `data/` and `results/` are relative.

## How to reproduce

1. **Download the data** (subjects 1 to 10). In `01_load_data.py` use `range(1, 11)`, then:
   ```bash
   python 01_load_data.py
   ```
2. **Optional sanity checks:**
   ```bash
   python 03_check_epochs.py       # expect (45, 64, 640)
   python 04_check_subjects.py     # use range(1, 11) there as well
   python 05_check_splits.py
   ```
3. **Delete old results** (the savers append, so old rows would be duplicated):
   ```bash
   del results\*.csv               # Linux/macOS: rm results/*.csv
   ```
4. **Train and test the models** (several hours on a CPU):
   ```bash
   python run_eegnet.py full       # subjects 1-10, seeds 0-2
   python run_shallow.py           # TODO: add the exact command/arguments
   ```
   Running `python run_eegnet.py` without `full` is a quick test (subject 1, one seed).
5. **Evaluate and plot:**
   ```bash
   python evaluate.py eegnet shallow
   python evaluate.py eegnet shallow --subject 1 --fold -1   # learning curves of one subject, mean over folds
   ```
   Plots are saved in `results/plots/`, and the per-subject table in `results/subject_accuracy.csv`. Keep backup copies of result files **outside** `results/`, because `evaluate.py` treats every `predictions_*.csv` in that folder as a model.

## Results

Test accuracy per subject, mean over 3 seeds and 5 folds (45 trials per subject and seed). Above chance (one-sided binomial test, p < 0.05, n = 45) needs about 64%.

| Subject | EEGNet | Shallow ConvNet |
|---|---|---|
| 1 | 0.904 | TODO |
| 2 | 0.859 | TODO |
| 3 | 0.526 | TODO |
| 4 | 0.689 | TODO |
| 5 | 0.504 | TODO |
| 6 | 0.511 | TODO |
| 7 | 0.778 | TODO |
| 8 | 0.904 | TODO |
| 9 | 0.474 | TODO |
| 10 | 0.733 | TODO |
| **Mean** | **0.688** | TODO |

EEGNet: accuracy varies strongly between participants. Six subjects (1, 2, 4, 7, 8, 10) are above chance and four (3, 5, 6, 9) are at chance level, which is typical for motor imagery BCI data. TODO: add the model comparison (paired Wilcoxon signed-rank test over the 10 subjects) once both result sets are complete.

## Notes and limitations

- Only about 45 trials per subject (about 28 for training in each fold, and about 8 for validation), so single-fold accuracies are noisy.
- Seeds reshuffle the same 45 trials and are not independent samples, so statistics use **one accuracy per subject**.
- Folds are shuffled over time, so neighboring trials with slow drifts can end up in both train and test.
- The filter band (8 to 30 Hz) was taken from the motor imagery literature and not tuned.
- The learning-curve plots that average over many runs only show epochs where at least half of the runs are still training, so late epochs mostly describe subjects that train longer.


