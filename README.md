# KNN-Classifier
KNN Classifier for the Computer Graphics class

import numpy as np
import pickle
import os
import urllib.request
import tarfile


# Full python code for implementing KNN classifier


class NearestNeighbor:
    def __init__(self):
        pass

    def train(self, X, y):
        self.Xtr = X
        self.ytr = y

    def predict(self, X):
        num_test = X.shape[0]
        Ypred = np.zeros(num_test, dtype=self.ytr.dtype)

        for i in range(num_test):
            distances = np.sum(np.abs(self.Xtr - X[i, :]), axis=1)
            min_index = np.argmin(distances)
            Ypred[i] = self.ytr[min_index]

        return Ypred
    

# Download CIFAR-10


def load_cifar10():
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    filename = "cifar-10-python.tar.gz"
    folder = "cifar-10-batches-py"

    if not os.path.exists(folder):
        print("Downloading CIFAR-10...")
        urllib.request.urlretrieve(url, filename)

        print("Extracting...")
        with tarfile.open(filename, "r:gz") as tar:
            tar.extractall()

    def load_batch(file):
        with open(file, "rb") as f:
            data = pickle.load(f, encoding="bytes")
            X = data[b"data"]
            y = np.array(data[b"labels"])
            return X, y


    # load training data

    X_train = []
    y_train = []

    for i in range(1, 6):
        X, y = load_batch(f"{folder}/data_batch_{i}")
        X_train.append(X)
        y_train.append(y)

    X_train = np.concatenate(X_train)
    y_train = np.concatenate(y_train)

    # load test data

    X_test, y_test = load_batch(f"{folder}/test_batch")

    return X_train, y_train, X_test, y_test


X_train, y_train, X_test, y_test = load_cifar10()

print("Original shape:", X_train.shape)


# Flatten images from 32 × 32 × 3 to 3072 features


X_train = X_train[:5000].astype(np.float32)
y_train = y_train[:5000]
X_test = X_test[:500].astype(np.float32)
y_test = y_test[:500]

nn = NearestNeighbor()
nn.train(X_train, y_train)

predictions = nn.predict(X_test)

print("Predictions:", predictions)


# Try different K values


def predict_knn(Xtr, ytr, Xte, k):
    num_test = Xte.shape[0]
    Ypred = np.zeros(num_test, dtype=ytr.dtype)

    for i in range(num_test):
        distances = np.sum(np.abs(Xtr - Xte[i, :]), axis=1)
        knn_indices = np.argsort(distances)[:k]
        knn_labels = ytr[knn_indices]
        Ypred[i] = np.bincount(knn_labels).argmax()

    return Ypred

for k in [1, 3, 5, 7]:
    predictions = predict_knn(nn.Xtr, nn.ytr, X_test, k)
    accuracy = np.mean(predictions == y_test.flatten())
    print("k =", k, "accuracy =", accuracy)

# k value accuracy
 # k = 1 accuracy = 0.29
 # k = 3 accuracy = 0.278
 # k = 5 accuracy = 0.302
 # k = 7 accuracy = 0.302


 # Compare distance L1 and L2


class NearestNeighbor:
    def __init__(self):
        pass

    def train(self, X, y):
        self.Xtr = X
        self.ytr = y

    def predict(self, X, distance_type="L1"):
        num_test = X.shape[0]
        Ypred = np.zeros(num_test, dtype=self.ytr.dtype)

        for i in range(num_test):

            if distance_type == "L1":
                distances = np.sum(np.abs(self.Xtr - X[i, :]), axis=1)

            elif distance_type == "L2":
                distances = np.sum((self.Xtr - X[i, :]) ** 2, axis=1)

            else:
                raise ValueError("Use 'L1' or 'L2'")

            min_index = np.argmin(distances)
            Ypred[i] = self.ytr[min_index]

        return Ypred

nn = NearestNeighbor()
nn.train(X_train, y_train)

pred_l1 = nn.predict(X_test, distance_type="L1")
pred_l2 = nn.predict(X_test, distance_type="L2")

print("L1 accuracy:", np.mean(pred_l1 == y_test))
print("L2 accuracy:", np.mean(pred_l2 == y_test))

# Distance accuracy
 # L1 accuracy: 0.29
 # L2 accuracy: 0.274


# Show confusion matrix


import numpy as np

def confusion_matrix_manual(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)

    for true, pred in zip(y_true, y_pred):
        cm[int(true)][int(pred)] += 1

    return cm

y_true = y_test.flatten()
y_pred = predictions

cm = confusion_matrix_manual(y_true, y_pred, num_classes=10)

print(cm)


 # perform 5-fold cross-validation on the training subset to select the best value of K


k_values = [1, 3, 5, 7, 9]
num_folds = 5

y_train = y_train.flatten()


indices = np.arange(len(X_train))
np.random.shuffle(indices)
X_train = X_train[indices]
y_train = y_train[indices]

fold_size = len(X_train) // num_folds

k_accuracies = []

for k in k_values:
    accuracies = []

    for i in range(num_folds):
        start = i * fold_size
        end = (i + 1) * fold_size

        X_val = X_train[start:end]
        y_val = y_train[start:end]

        X_tr = np.concatenate((X_train[:start], X_train[end:]), axis=0)
        y_tr = np.concatenate((y_train[:start], y_train[end:]), axis=0)

        preds = predict_knn(X_tr, y_tr, X_val, k)
        acc = np.mean(preds == y_val)

        accuracies.append(acc)

    mean_acc = np.mean(accuracies)
    k_accuracies.append(mean_acc)

    print("k =", k, "Mean CV accuracy =", mean_acc)


    # k = 1 Mean CV accuracy = 0.29979999999999996
    # k = 3 Mean CV accuracy = 0.2874
    # k = 5 Mean CV accuracy = 0.302
    # k = 7 Mean CV accuracy = 0.3084
    # k = 9 Mean CV accuracy = 0.31660000000000005

    # K vs Accuracy:
    # k=1: ############## (0.300)


print("\nK vs Accuracy:")
for k, acc in zip(k_values, k_accuracies):
    bar = "#" * int(acc * 50)   # scale bar
    print(f"k={k}: {bar} ({acc:.3f})")

    import matplotlib.pyplot as plt

plt.plot(k_values, k_accuracies, marker='o')
plt.xlabel("K value")
plt.ylabel("Mean CV Accuracy")
plt.title("5-Fold Cross Validation")
plt.show()


print("\nK vs Mean Cross-Validation Accuracy")

for k, acc in zip(k_values, k_accuracies):
    print(f"K = {k} | Accuracy = {acc:.3f}")

    print("\nGraph (K vs Accuracy)\n")

for k, acc in zip(k_values, k_accuracies):
    bar = "#" * int(acc * 100)
    print(f"{k:>2} | {bar} ({acc:.3f})")
