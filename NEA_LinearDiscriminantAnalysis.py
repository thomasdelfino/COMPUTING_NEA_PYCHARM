
import mne
import numpy as np
from mne.datasets.sleep_physionet.age import fetch_data


mne.set_log_level("warning")
annotation_event_id = {
    "Sleep stage W": 1,
    "Sleep stage 1": 2,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}

# We want to combine stages 3 and 4, and 1 and 2, to add a layer of abstraction for the user, and make classification easier

event_id = {
    "Awake": 1,
    "Light Sleep": 2,
    "Deep Sleep": 3,
    "REM Sleep": 4,
}

frequency_bands = {
    "delta": [0.5, 4.5],
    "theta": [4.5, 8.5],
    "beta": [8.5, 11.5],
    "alpha": [11.5, 15.5],
    "sigma": [15.5, 30.5],
}

# tmin and tmax represent when epochs should start / finish
tmin = 0.0
tmax = 30.0

def load_epochs(subject_index):
    # Each participant has a subject number, and recording_number (indicating which night is shown)
    # Subject number indicates which subject out of the 74 is selected
    # All variables have the suffix local so they don't shadow global variable

    [subject_files] = fetch_data(subjects=[subject_index], recording=[
        1])  # Recording represents the night / session that is being loaded, 1st or 2nd

    raw_file_local = mne.io.read_raw_edf(
        subject_files[0],  # 0 for the raw file, 1 for the histogram of the participant
        stim_channel="Event marker",
        infer_types=True,
        exclude=['horizontal', 'oro-nasal', 'submental', 'rectal'],
        # Not all channels in the data can be available to the user e.g. rectal temperature
        preload=True,
        verbose="error"
    )

    # Remove frequencies <0.5 and >30.0 as these are likely not from the participant / will not help the model
    raw_file_local.filter(l_freq=0.5, h_freq=30.0, method="iir")  # Basic preprocessing

    # Reading and setting the annotations
    annotations_local = mne.read_annotations(subject_files[1])

    # Crop annotations subroutine
    sleep_start = annotations_local[1]["onset"] - 30 * 4 * 60  # Change to more than 4 hours before onset?? I don't think the classes are balanced
    sleep_end = annotations_local[-2]["onset"] + 30 * 4 * 60
    annotations_local.crop(sleep_start, sleep_end)

    raw_file_local.set_annotations(annotations_local)

    # Normally, mne.events_from_annotations returns a tuple so the underscore in "events, _" ensures that only the events is saved to the variable
    events_local, _ = mne.events_from_annotations(raw_file_local, event_id=annotation_event_id, chunk_duration=30.0)

    # Create a dictionary linking the number of events to a label
    event_id_local = dict(awake=1, light_sleep=2, deep_sleep=3, rem=4)
    tmax = 30.0 - 1.0 / raw_file_local.info["sfreq"]

    epochs_local = mne.Epochs(
        raw_file_local,
        events=events_local,
        event_id=event_id_local,
        tmin=tmin,  # Set as 0.0
        tmax=tmax,  # Set as 30.0
        proj=True,
        picks=['Fpz-Cz', 'Pz-Oz'],  # Event marker not included otherwise the model may be fed the true sleep stage
        baseline=None,
        preload=True,
    )

    return epochs_local

# Not my own code yet just for proof of concept

def eeg(epochs):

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


# LDA constants
participants = 3


all_epochs = []
for subject_index in range(participants):
    epochs = load_epochs(subject_index)
    print(subject_index)
    all_epochs.append(epochs)

# ------------------- OWN code -----------------
input = []
target_output = []
groups = []

epoch_num = 0
for epoch in all_epochs:
    print("Processing participants", str(epoch_num))
    input_epoch = eeg(epochs)
    target_output_epoch = epochs.events[:, 2] # Only selects the final column
    group_epoch = [epoch_num] * len(target_output_epoch)

    input.append(input_epoch)
    target_output.append(target_output_epoch)
    groups.append(group_epoch)

    epoch_num += 1  # Increment

# Change to proper size for sklearn models
input = np.concatenate(input, axis=0)
target_output = np.concatenate(target_output, axis=0)
groups = np.concatenate(groups, axis=0)




# ----------------------------- LDA -------------------------------

# Constants
sleep_classes_means = []
number_of_class_epochs = []
sleep_classes = np.unique(target_output) # This is a list [1, 2, 3, 4] and each represents a different class
# Awake: 1, Light Sleep: 2, Deep Sleep: 3, REM: 4

N = input.shape[0]
K = len(sleep_classes)

# Better name for total_covariances
total_covariance_matrices_sum = np.zeros((10, 10))
covariance_matrices_sum = np.zeros((10, 10))
covariance_matrix = np.zeros((10, 10))

output = []


# Compute the mean of each class AND the number of epochs for each class

for sleep_class in sleep_classes:
    mask = (target_output == sleep_class) # I had to look up how do only select each class
    input_sleep_stage = input[mask]

    # Creating the right size numpy array for the calculations

    num_of_rows = input_sleep_stage.shape[0]
    num_of_columns = input_sleep_stage.shape[1] # How many columns there are, always 10

    sleep_stage_sum = np.zeros((1, num_of_columns))

    # Calculating mean by adding all of them then dividing
    for row in input_sleep_stage:
        sleep_stage_sum = np.add(sleep_stage_sum, row)
    sleep_stage_mean = np.divide(sleep_stage_sum, num_of_rows)

    # Finially adding them to the list of means
    # Add the number of epochs for each class

    sleep_classes_means.append(sleep_stage_mean)
    number_of_class_epochs.append(num_of_rows)


# Compute the prior beliefs for each of the sleep classes
sleep_classes_priors = np.divide(number_of_class_epochs,  N)


# Compute covariance matrix - Later iteration might combine this with computing means and number of epoch?
for sleep_class in sleep_classes:
    covariance_matrices_sum = np.zeros((10, 10))
    mask = (target_output == sleep_class)
    input_sleep_stage = input[mask]

    for row in input_sleep_stage:
        # Subtract 1 as sleep_classes is [1, 2, 3, 4] and we want indexed from 0
        point_to_mean = np.subtract(row, sleep_classes_means[sleep_class - 1])
        covariance_matrix = np.outer(point_to_mean, np.transpose(point_to_mean))

        covariance_matrices_sum = np.add(covariance_matrices_sum, covariance_matrix)

    total_covariance_matrices_sum = np.add(total_covariance_matrices_sum, covariance_matrices_sum)

covariance_matrix = np.divide(covariance_matrices_sum, 1 / (N - K))


def linear_discriminant_function(x, covariance_matrix, class_mean, prior):
    sigma_inverse_times_mean = np.linalg.solve(covariance_matrix, class_mean.T).T
    # @ sign is matrix multiplication
    first_term = x @ sigma_inverse_times_mean
    second_term = - 0.5 * class_mean @ sigma_inverse_times_mean
    third_term = np.log(prior)

    delta_k = first_term + second_term + third_term
    return delta_k

print(covariance_matrix.shape)
print(sleep_classes_means[0].shape)
sigma_inverse_times_mean = np.linalg.solve(covariance_matrix, sleep_classes_means[0].T).T
print(sigma_inverse_times_mean.shape)


"""
for c in sleep_classes:
    output.append(linear_discriminant_function(input, covariance_matrix, sleep_classes_means[c - 1], sleep_classes_priors[c - 1]))

"""





