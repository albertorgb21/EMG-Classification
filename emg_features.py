import numpy as np

# Function that calculates RMS value of a signal
def rms(signal):
    return (signal**2).mean()**0.5

# Function that calculates MAV value of a signal
def mav(signal):
    signal = np.asarray(signal)
    return float(np.mean(np.abs(signal)))

# Function that calculates the WL value of a signal
def wl(signal):
    return (signal.diff().abs()).sum()

# Function that calculates the ZC value of a signal
def zc(signal, threshold=0.01):
    # Count zero-crossings
    zero_crossings = ((signal[:-1] * signal[1:]) < 0)

    # Remove zero-crossings below the threshold
    valid_crossings = zero_crossings > threshold

    return valid_crossings.sum()

# Function to calculate the SSC value of a signal
def ssc(signal, threshold=0.01):
    signal = np.asarray(signal)
    left_diff = signal[1:-1] - signal[:-2]
    right_diff = signal[1:-1] - signal[2:]
    valid_changes = (left_diff * right_diff) >= threshold
    return int(np.sum(valid_changes))

# Function to calculate the WAMP value of a signal
def wamp(signal, threshold=0.01):
    signal = np.asarray(signal)
    differences = np.abs(np.diff(signal))
    return int(np.sum(differences > threshold))

# Function to calculate the MNF value of a signal
def mnf(signal):
    signal = np.asarray(signal)
    n = len(signal)
    if n == 0:
        return 0
    # Calculate the power spectrum
    power_spectrum = np.abs(np.fft.fft(signal))**2
    frequencies = np.fft.fftfreq(n)
    # Calculate the mean frequency
    mean_frequency = np.sum(frequencies * power_spectrum) / np.sum(power_spectrum)
    return mean_frequency

# Function to calculate the MDF value of a signal
def mdf(signal):
    signal = np.asarray(signal)
    n = len(signal)
    if n == 0:
        return 0
    # Calculate the power spectrum
    power_spectrum = np.abs(np.fft.fft(signal))**2
    frequencies = np.fft.fftfreq(n)
    # Calculate the median frequency
    cumulative_power = np.cumsum(power_spectrum)
    total_power = cumulative_power[-1]
    median_frequency_index = np.searchsorted(cumulative_power, total_power / 2)
    median_frequency = frequencies[median_frequency_index]
    return median_frequency