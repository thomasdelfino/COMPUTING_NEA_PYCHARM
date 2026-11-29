import matplotlib.pyplot as plt
import mne
import numpy as np
import joblib
#import flask
from mne.datasets.sleep_physionet.age import fetch_data # Remove this once I figure out how to send files from website to here

# ----------------------- Constants ----------------------------
frequency_bands = {
    "delta": [0.5, 4.5],
    "theta": [4.5, 8.5],
    "alpha": [8.5, 11.5],
    "sigma": [11.5, 15.5],
    "beta": [15.5, 30.5],
}

epoch_length = 30.0

# ----------------------- Constants ----------------------------




# ----------------------- Subroutines ----------------------------

def eeg(epochs): # Fix this once i understand what it does

    psd = epochs.compute_psd(picks="eeg", fmin=0.5, fmax=30.0) # Multitaper
    psds, frequencies = psd.get_data(return_freqs=True)

    # Normalization WHAT IS THIS
    psds = psds / np.sum(psds, axis=-1, keepdims=True)

    # SLICE AND average EACH band to get
    # End data should look like ()epoch, 2 * bands number

    X = []
    for min_frequency, max_frequency in frequency_bands.values(): # Split into two for loops!!

        # og line
        # psds_band = psds[0:, 0:, (frequencies >= fmax) & (freqs < fmax).mean(axis=-1)]
        freq_mask = (frequencies >= min_frequency) & (frequencies < max_frequency)
        psds_band = psds[:, :, freq_mask].mean(axis=-1)
        X.append(psds_band.reshape(len(psds), - 1))

    return np.concatenate(X, axis=1)

# ----------------------- Subroutines ----------------------------





# ----------------------- Loading Data ----------------------------
# Remove this once I figure out how to send files from website to here
[subject_files] = fetch_data(subjects=[2], recording=[1])

raw_file = mne.io.read_raw_edf(
    subject_files[0],
    stim_channel="Event marker",
    infer_types=True,
    exclude=['horizontal', 'oro-nasal', 'submental', 'rectal'], # Exclude everything except Fpz-Oz?
    preload=True,
    verbose="error"
    )

# Remove frequencies <0.5 and >30.0 as these are likely not from the participant / will not help the model
raw_file.filter(l_freq=0.5, h_freq=30.0, method="iir") # Basic preprocessing


epochs = mne.make_fixed_length_epochs(
    raw_file,
    duration=epoch_length,
    preload = True,
    overlap=0,
)
# ----------------------- Loading Data ----------------------------





# ----------------------- Creating Histogram ------------------------

X = []
X_epoch = eeg(epochs) # Change these names to be more informative
X.append(X_epoch)
X_new = np.concatenate(X, axis=0)


# Warning!!! AI code just used for proof of concept
new_model = joblib.load("test_model.joblib")
predictions = new_model.predict(X_new)



stage_names = {1: "Wake", 2: "Light Sleep", 3:"Deep Sleep", 4:"REM"}



level = {'Wake': 0, 'Light Sleep': 1, 'Deep Sleep': 2, 'REM': 3}


y = np.array([level[stage_names[p]] for p in predictions])



t_hours = np.arange(len(predictions)) * epoch_length / 3600

fig, ax = plt.subplots(figsize=(12, 3))
ax.scatter(t_hours, y, s=15)
ax.set_yticks(list(level.values()))
ax.set_yticklabels(list(level.keys()))
ax.set_xlabel("Time (hours)")
ax.set_ylabel("Sleep stage")
ax.set_title("Predicted hypnogram")
ax.set_xlim(0, t_hours[-1])
plt.tight_layout()
plt.show()



