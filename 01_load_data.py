from mne.datasets import eegbci

subject = 1
runs = [6, 10, 14]

files = eegbci.load_data(subject, runs, path="data")
print(files)