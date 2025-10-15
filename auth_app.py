import numpy as np
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Shannon-Fano
def shannon_fano(symbols_freq):
    if len(symbols_freq) <= 1:
        return {symbols_freq[0][0]: '0'} if symbols_freq else {}

    symbols_freq = sorted(symbols_freq, key=lambda x: -x[1])
    total = sum(freq for _, freq in symbols_freq)

    accum = 0
    for i in range(len(symbols_freq)):
        accum += symbols_freq[i][1]
        if accum >= total / 2:
            break

    left = symbols_freq[:i+1]
    right = symbols_freq[i+1:]

    left_codes = shannon_fano(left)
    right_codes = shannon_fano(right)

    codes = {}
    for s in left_codes:
        codes[s] = '1' + left_codes[s]
    for s in right_codes:
        codes[s] = '0' + right_codes[s]
    return codes

# Encode image with integer representation of Shannon-Fano codes
def compress_image_with_codes(img_array):
    flat = img_array.flatten()
    counter = Counter(flat)
    freqs = list(counter.items())
    codes = shannon_fano(freqs)
    int_code_vector = [int(codes[p], 2) for p in flat]
    return np.array(int_code_vector, dtype=np.int32)

# Load and compress MNIST
def load_and_compress(limit_train=60000, limit_test=10000):
    mnist_train = MNIST(root='./data', train=True, download=True, transform=ToTensor())
    mnist_test = MNIST(root='./data', train=False, download=True, transform=ToTensor())

    def compress_dataset(dataset, limit):
        data, labels = [], []
        for i in range(limit):
            img, label = dataset[i]
            img = (img[0].numpy() * 255).astype(np.uint8)
            compressed = compress_image_with_codes(img)
            data.append(compressed)
            labels.append(label)
        return np.array(data), np.array(labels)

    X_train, y_train = compress_dataset(mnist_train, limit_train)
    X_test, y_test = compress_dataset(mnist_test, limit_test)
    return X_train, y_train, X_test, y_test

# MLP Model
def create_mlp(input_size=784, hidden_size=256, num_classes=10):
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, num_classes)
    )

# Train MLP
def train_mlp(X_train, y_train, X_test, y_test, epochs=5, lr=0.01):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_mlp().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)

    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            inputs = torch.tensor(X_test, dtype=torch.float32).to(device)
            labels = torch.tensor(y_test).to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            acc = (preds == labels).float().mean().item() * 100
            print(f"Epoch {epoch+1}/{epochs} - Accuracy: {acc:.2f}%")

# Main
if __name__ == "__main__":
    print("Chargement et compression avec codes Shannon-Fano...")
    X_train, y_train, X_test, y_test = load_and_compress()

    # Normalisation
    X_train = X_train / X_train.max()
    X_test = X_test / X_test.max()

    # KNN
    print("\n[+] KNN (k=3)...")
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)
    y_pred_knn = knn.predict(X_test)
    acc_knn = accuracy_score(y_test, y_pred_knn)
    print(f"Accuracy (KNN): {acc_knn * 100:.2f}%")

    # Random Forest
    print("\n[+] Random Forest...")
    rf = RandomForestClassifier(n_estimators=100,max_depth=20, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print(f"Accuracy (Random Forest): {acc_rf * 100:.2f}%")

    # MLP
    print("\n[+] MLP...")
    train_mlp(X_train, y_train, X_test, y_test)
