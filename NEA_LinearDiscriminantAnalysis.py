from math import pi
from math import e
from math import log
import mne
from mne.datasets.sleep_physionet.age import fetch_data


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
    annotations_local = mne.read_annotations(subject_files[night])

    # Crop annotations subroutine
    sleep_start = annotations_local[1][
                      "onset"] - 30 * 4 * 60  # Change to more than 4 hours before onset?? I don't think the classes are balanced
    sleep_end = annotations_local[-2]["onset"] + 30 * 4 * 60
    annotations_local.crop(sleep_start, sleep_end)

    raw_file_local.set_annotations(annotations_local)

    # Normally, mne.events_from_annotations returns a tuple so the underscore in "events, _" ensures that only the events is saved to the variable
    events_local, _ = mne.events_from_annotations(raw_file_local, event_id=annotation_event_id, chunk_duration=30.0)

    # Create a dictionary linking the number of events to a label
    event_id_local = dict(awake=1, light_sleep=2, deep_sleep=3, rem=4)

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

    epochs_train_local = epochs_local.copy().crop(tmin=0.0,
                                                  tmax=30.0)  # Would need to find out if 0 - 30 is an appropriate crop, and no crop may be needed at all

    labels_local = epochs_local.events[0:len(epochs_local), -1]


all_epochs = []
for subject_index in range(7):
    epochs = load_epochs(subject_index)
    print(subject_index)
    all_epochs.append(epochs)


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



