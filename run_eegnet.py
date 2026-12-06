import sys

from eegnet import EEGNet, count_parameters
from train import run_subject

N_CHANS, N_TIMES = 64, 640

CONFIG = dict(F1=8, D=2, kernel_length=80, sep_kernel=16, dropout=0.5)
TRAIN = dict(max_epochs=200, lr=1e-3, batch_size=16, patience=25)


def build_eegnet():
    return EEGNet(n_chans=N_CHANS, n_times=N_TIMES, n_classes=2, **CONFIG)


if __name__ == "__main__":
    print("EEGNet trainable parameters:", count_parameters(build_eegnet()))

    # python run_eegnet.py        -> quick test: subject 1, 1 seed
    # python run_eegnet.py full   -> subjects 1-10, 5 seeds
    if len(sys.argv) > 1 and sys.argv[1] == "full":
        subjects, seeds = range(1, 11), (0, 1, 2, 3, 4)
    else:
        subjects, seeds = [1], (0,)

    for s in subjects:
        run_subject("eegnet", build_eegnet, s, seeds=seeds, **TRAIN)