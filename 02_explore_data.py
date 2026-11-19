from pathlib import Path
from mne.io import concatenate_raws, read_raw_edf
import numpy as np

data_dir = Path("data/MNE-eegbci-data/files/eegmmidb/1.0.0/S001")
runs = [6, 10, 14]

raws = [read_raw_edf(data_dir / f"S001R{r:02d}.edf", preload=True) for r in runs]
raw = concatenate_raws(raws)
labels, counts = np.unique(raw.annotations.description, return_counts=True)


print(raw.info)
print(raw.annotations)
print(dict(zip(labels, counts)))