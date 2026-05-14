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

foregroundimage_list = glob.glob( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/pos/*.h5', recursive=True)
positive_samples = []
for pos_sample in foregroundimage_list:
    # Load from HDF5 file
    with h5py.File(pos_sample, 'r') as f:
        loaded_embedding = f['embedding'][:]
    positive_samples.append(loaded_embedding)
positive_samples = np.array(positive_samples)
positive_samples = positive_samples[::2,:]
positive_samples = positive_samples.squeeze()

negativeimage_list = glob.glob( '/home/yartan/PycharmProjects/mil-lab/Ki67_classifier/h5_files/neg/*.h5', recursive=True)
negative_samples = []
for neg_sample in negativeimage_list:
    # Load from HDF5 file
    with h5py.File(neg_sample, 'r') as f:
        loaded_embedding = f['embedding'][:]
    negative_samples.append(loaded_embedding)
negative_samples = np.array(negative_samples)
negative_samples = negative_samples.squeeze()

# Create labels (1 for positive, 0 for negative)
positive_labels = np.ones(positive_samples.__len__())  # Positive class
negative_labels = np.zeros(negative_samples.__len__())  # Negative class

# Combine data and labels
X = np.vstack([positive_samples, negative_samples])  # Shape: 11000x2560
y = np.hstack([positive_labels, negative_labels])  # Shape: 11000

# Optional: Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardize features (recommended for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

CC = [1.0, 10.0, 100.0]
count = 0
train_accuracy = [0,0,0]
test_accuracy = [0,0,0]
for cc in CC:
    # Train non-linear SVM (using RBF kernel)
    print( f"Training SVM classifier with C value {cc}...")
    svm_classifier = SVC(kernel='rbf', C=cc, gamma='scale', probability=True, random_state=42)
    svm_classifier.fit(X_train_scaled, y_train)

    # Evaluate on test set (optional)
    train_accuracy[count] = svm_classifier.score(X_train_scaled, y_train)
    test_accuracy[count] = svm_classifier.score(X_test_scaled, y_test)
    print(f"Training accuracy: {train_accuracy[count]:.4f}")
    print(f"Test accuracy: {test_accuracy[count] :.4f}")
    count+=1

indis = np.argmax( np.array( test_accuracy) )

CC_optimal = CC[indis]
svm_classifier = SVC(kernel='rbf', C=CC_optimal, gamma='scale', probability=True, random_state=42)
svm_classifier.fit(X_train_scaled, y_train)

# Save the model and scaler for later use
joblib.dump(svm_classifier, 'svm_classifier_wBCI.pkl')
joblib.dump(scaler, 'scaler_wBCI.pkl')

print("Model saved successfully!")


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
test_samples = np.array(positive_samples)
test_samples = test_samples.squeeze()

predictions, probabilities = predict_with_svm(test_samples)

out = 1

