## Shallow ConvNet

Shallow ConvNet (Schirrmeister et al., 2017) imitates the classic motor imagery pipeline: a temporal convolution (frequency filter), a spatial convolution over all 64 channels, batch norm, squaring, average pooling and a log (approximate log band power), then dropout and one dense layer with 2 outputs (fists vs. feet). Files: `shallow_convnet.py`, `run_shallow.py`, `tune_shallow.py`.

**160 Hz adaptation.** The original model was designed for 250 Hz data. The temporal kernel and the pooling lengths were scaled by 0.64: kernel 25 to 16, pooling 75 (stride 15) to 48 (stride 10).

**Final settings.** 10 filters, temporal kernel 1x16, spatial kernel 64x1, pooling 1x48 (stride 10), dropout 0.5. Adam, lr 3e-4, batch size 16, max 400 epochs, early stopping on validation loss (patience 100). No max-norm constraint. **7,742 trainable parameters.**

| Layer | Setting | Parameters |
|---|---|---|
| Temporal conv | 10 filters, 1x16 | 160 |
| Spatial conv | 10 filters, 64x1 | 6,400 |
| Batch norm | 10 channels | 20 |
| Square, average pool, log | pool 1x48, stride 10 | 0 |
| Dropout | p = 0.5 | 0 |
| Dense | 580 to 2 | 1,162 |
| **Total** | | **7,742** |

**Hyperparameter tuning** (`tune_shallow.py`): learning rate {1e-4, 3e-4} x filters {10, 20, 40}, on subjects 1 and 2, seed 0, 5-fold CV. Selected by the lowest **validation loss**, not test accuracy. Results are in `results/tuning_shallow.csv`.

| lr | Filters | Val loss | Val acc | Test acc |
|---|---|---|---|---|
| 1e-4 | 10 | 0.389 | 0.800 | 0.856 |
| 1e-4 | 20 | 0.475 | 0.738 | 0.778 |
| 1e-4 | 40 | 0.505 | 0.738 | 0.744 |
| **3e-4** | **10** | **0.303** | **0.838** | **0.900** |
| 3e-4 | 20 | 0.445 | 0.838 | 0.811 |
| 3e-4 | 40 | 0.565 | 0.713 | 0.689 |

The first, untuned setting (40 filters, lr 1e-3, 200 epochs, patience 25; 107,762 parameters) memorized the roughly 28 training trials of a fold at once and early stopping restored near-random weights (subject 1: 0.467). A smaller model, a lower learning rate and a longer schedule fixed this.

**Results** (10 subjects, 5-fold CV, seeds 0 to 2; 5 seeds give 0.634). Mean accuracy **0.644**. Per subject: 0.830, 0.881, 0.489, 0.681, 0.556, 0.526, 0.681, 0.711, 0.459, 0.622. Above chance (p < 0.05, binomial test): subjects 1, 2, 4, 7, 8. Training accuracy reaches 1.0 within about 25 epochs while validation accuracy improves slowly, so the model overfits quickly with so few trials.

**Limitations.** Tuned on subjects 1 and 2 only (one seed, small grid, best values at the edge of the grid), so those two scores are optimistic. About 45 trials per subject, so scores are noisy.
