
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



