import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

# Assuming you have your tensors as numpy arrays
# positive_samples: 8000x2560 (positive class)
# negative_samples: 3000x2560 (negative class)

#####   Read h5py files later ##############
import h5py
import glob


# INFERENCE CODE
def predict_with_svm(new_samples):
    """
    Predict class labels for new samples using the trained SVM classifier

    Args:
        new_samples: numpy array of shape (n_samples, 2560)

    Returns:
        predictions: predicted class labels (0 or 1)
        probabilities: probability estimates for each class
    """
    # Load the saved model and scaler
    svm_classifier = joblib.load('svm_classifier_wBCI.pkl')
    scaler = joblib.load('scaler_wBCI.pkl')

    # Standardize the new samples
    new_samples_scaled = scaler.transform(new_samples)

    # Make predictions
    predictions = svm_classifier.predict(new_samples_scaled)
    probabilities = svm_classifier.predict_proba(new_samples_scaled)

    return predictions, probabilities

# Example usage for inference
# Assuming you have new samples to predict
# new_samples = np.random.randn(10, 2560)  # Example: 10 new samples
# predictions, probabilities = predict_with_svm(new_samples)
# print("Predictions:", predictions)
# print("Probabilities:", probabilities)

testimage_list = glob.glob( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/test_set/pos/*.h5', recursive=True)
test_samples = []
for pos_sample in testimage_list:
    # Load from HDF5 file
    with h5py.File(pos_sample, 'r') as f:
        loaded_embedding = f['embedding'][:]
    test_samples.append(loaded_embedding)
test_samples = np.array(test_samples)
test_samples = test_samples.squeeze()

predictions, probabilities = predict_with_svm(test_samples)

out = 1

