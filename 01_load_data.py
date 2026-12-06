from mne.datasets import eegbci

runs = [6, 10, 14]

for subject in range(1, 11):
    files = eegbci.load_data(subject, runs, path="data", update_path=False)
    print(subject, [f.name for f in files])