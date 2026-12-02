from math import pi
from math import e
from math import log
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


# Compute the mean of each class


sleep_classes_means = [] # Initialise
sleep_classes = np.unique(target_output) # This is a list [1, 2, 3, 4] and each represents a different class
# Awake: 1, Light Sleep: 2, Deep Sleep: 3, REM: 4

for i in sleep_classes:
    mask = (target_output == i) # I had to look up how do only select each class
    input_sleep_stage = input[mask]

    # Creating the right size numpy array for the calculations
    # These names still aren't very informative, even less with sleep stage suffix added
    N_sleep_stage = input_sleep_stage.shape[0]
    M_sleep_stage = input_sleep_stage.shape[1]

    sleep_stage_sum = np.zeros((1, M_sleep_stage))

    # Calculating mean by adding all of them
    for row in input_sleep_stage:
        sleep_stage_sum = np.add(sleep_stage_sum, row)

    # Then dividing
    sleep_stage_mean = np.divide(sleep_stage_sum, N_sleep_stage)

    # Finially adding them to the list of means
    sleep_classes_means.append(sleep_stage_mean)



# Compute the mean of all of the data

N = input.shape[0] # Although these variable names aren't descriptive they are what is used in the paper
M = input.shape[1] # The names can be changed later to be more informative

total_sum = np.zeros((1, M))
for row in input:
    total_sum = np.add(total_sum, row)

total_mean = np.divide(total_sum, N)


# Testing to see if the means match

test_sum = np.zeros((1, 10))
for i in sleep_classes_means:
    test_sum = np.add(test_sum, i)
test_mean = np.divide(test_sum, 4)

print(test_mean)
print(total_mean)





# Compute between class matrix

# NEED TO STORE Ni in the computing of means into an numpy array 
sleep_classes_N = []


# need a better name 
between_class_matrix = np.zeros((10, 10)) #Sb is an (M X M) matrix 
num_of_classes = 4 # sleep_classes = np.unique(target_output) ????


for c in range(num_of_classes): # c was used in the paper 
  distance_to_mean = np.subtract(sleep_classes_means[c], total_mean)
  between_class_matrix = np.add( np.matmul(np.matmul(distance_to_mean, sleep_classes_N[c]), np.transpose(distance_to_mean)) # can i do this for matrices / non commutative?





                                

# Compute within class matrix 

within_class_matrices = []

within_class_matrix = np.zeros((10, 10))

# Better name for W 
W = np.zeros() # size of W???
Ws = []


for j in range(num_of_classes): # sleep_classes = np.unique(target_output) ????
  # Reset within_class_matrix
  within_class_matrix = np.zeros((10, 10))

  # Reset W
  W = np.zeros() # size of W???

  mask = (target_output == i) # I had to look up how do only select each class  
  input_sleep_stage = input[mask]
  for i in input_sleep_stage: 
    point_to_mean = np.subtract(i, sleep_classes_means[j])
    within_class_matrix = np.matmul(point_to_mean, np.transpose(point_to_mean))

    within_class_matrices.append(within_class_matrix)

    # Might as well compute W here as i have everything 
    # then maybe i dont need within_class_matrices

    W = np.matmul(np.inverse(within_class_matrix), between_class_matrix)

    W_eigenvalues, W_eigenvectors = numpy.linalg.eig(W)





# Then we need to sort eigenvectors by their eigenvalues 
# and project into lower dimensional space???

"""
num_epochs = len(all_epochs)
#num_light_sleep_epochs =
#num_deep_sleep_epochs =
#num_rem_epochs =
#num_awake_epochs =

# Put ALL of this in a for loop, and change K for each class
prior_k =

# Find mean for each class
for sleep_class in classes:


means()

for epoch in light_sleep_epochs:
    epoch_sum += epoch
sum(light_sleep_epochs)

mean_light_sleep = epoch_sum / num_light_sleep_epochs

# Compute sigma / shared covariance
sigma = 1 / num_epoch - K # What is K


sigma = sigma * ()

# Assume normally distributed
# Own mean but SHARED covariance, so the covariance in the function would be the same
def gaussian(mean, covariance, dimensions):
    coefficient = 1 / ((2 * pi) ^ (dimensions / 2)) # Is ^ the same as **
    f = coefficient * (e ** (-0.5 * np.transpose(x - mean_x) * np.inverse(sigma) * (x - mean_x)))

# Bayes rule
posterior = gaussian() * prior_k / something
# BUT we dont need it because we just approx max for the numerator

weight_k = inverse(sigma) * mean_k
bias_k = (-0.5 * np.transpose(mean_k) * np.inverse(sigma) * mean_k) + ln (prior_k)

linear_discriminant_function = weight_k * x + bias_k

# Classification
y = argmax(linear_discriminant_function)

# Band powers are strongly correlated so ledoit-wolf classifier

# Evaluation metrics
"""







