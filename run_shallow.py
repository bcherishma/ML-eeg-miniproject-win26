import sys

from shallow_convnet import ShallowConvNet, count_parameters
from train import run_subject

N_CHANS, N_TIMES = 64, 640

# n_filters and lr were chosen by tune_shallow.py (lowest validation loss)
CONFIG = dict(n_filters=10, kernel_length=16, pool_length=48, pool_stride=10, dropout=0.5)
# longer schedule than EEGNet: this model learns more slowly
TRAIN = dict(max_epochs=400, lr=3e-4, batch_size=16, patience=100)


def build_shallow():
    return ShallowConvNet(n_chans=N_CHANS, n_times=N_TIMES, n_classes=2, **CONFIG)


if __name__ == "__main__":
    print("ShallowConvNet trainable parameters:", count_parameters(build_shallow()))

    # python run_shallow.py        -> quick test: subject 1, 1 seed
    # python run_shallow.py full   -> subjects 1-10, 5 seeds
    if len(sys.argv) > 1 and sys.argv[1] == "full":
        subjects, seeds = range(1, 11), (0, 1, 2, 3, 4)
    else:
        subjects, seeds = [1], (0,)

    for s in subjects:
        run_subject("shallow", build_shallow, s, seeds=seeds, **TRAIN)
