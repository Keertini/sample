import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from tensorflow.keras import layers
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.initializers import HeNormal, Zeros, RandomNormal, GlorotUniform
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from xgboost import XGBClassifier
import torch
import torch.nn as nn
import torch.optim as optim

print("\n===== Dataset Loading =====")
df = pd.read_csv("lab_dataset.csv")   # Or .read_excel("lab_dataset.xlsx")

X = df.drop("label", axis=1).values
y = df["label"].values

# Handle labels
if y.dtype == 'object' or y.dtype == 'str':
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
else:
    y_encoded = y.values if hasattr(y, "values") else y
num_classes = len(np.unique(y_encoded))

# Binary vs Multi-class setup
if num_classes == 2:
    final_activation = "sigmoid"
    loss_fn = "binary_crossentropy"
    output_units = 1
    y_final = y_encoded
else:
    final_activation = "softmax"
    loss_fn = "sparse_categorical_crossentropy"
    output_units = num_classes
    y_final = y_encoded

X_train, X_test, y_train, y_test = train_test_split(X, y_final, test_size=0.2, random_state=42)
print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {num_classes} classes")

print("\n===== XOR with MLP =====")
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]])
y_xor = np.array([[0],[1],[1],[0]])

xor_model = Sequential([
    Input(shape=(2,)),
    Dense(4, activation='relu'),
    Dense(1, activation='sigmoid')
])
xor_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
xor_model.fit(X_xor, y_xor, epochs=200, verbose=0)
preds = xor_model.predict(X_xor).round().flatten()
print("XOR Predictions:", preds)
print("Expected:", y_xor.flatten())

print("\n===== Gradient Boosting (XGBoost) =====")
xgb_model = XGBClassifier(eval_metric='logloss')
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
acc_xgb = accuracy_score(y_test, y_pred_xgb)
print("XGBoost Test Accuracy:", acc_xgb)

print("\n===== Computational Graph =====")
x = tf.constant(3.0)
y_tf = tf.constant(2.0)
z = tf.constant(5.0)
f = x * y_tf + z
print("f(x,y,z) = 3*2+5 =", f.numpy())

print("\n===== Neural Network in PyTorch =====")
X_torch = torch.tensor(X_train, dtype=torch.float32)
y_torch = torch.tensor(y_train, dtype=torch.long)

class Net(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.fc2 = nn.Linear(16, num_classes if num_classes > 2 else 2)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

net = Net(X.shape[1], num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.01)

for epoch in range(100):
    optimizer.zero_grad()
    outputs = net(X_torch)
    loss = criterion(outputs, y_torch)
    loss.backward()
    optimizer.step()
print("Final Training Loss:", loss.item())

print("\n===== Optimizers + Initialization =====")
model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(16, activation='relu', kernel_initializer=HeNormal()),
    Dense(output_units, activation=final_activation)
])
model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=5, batch_size=16,
                    validation_data=(X_test, y_test), verbose=0)
loss_val, acc_val = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy with He Initialization + Adam Optimizer: {acc_val:.4f}")

print("\n===== Overfitting Handling =====")
overfit_model = Sequential([
    Input(shape=(X.shape[1],)),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(output_units, activation=final_activation)
])
overfit_model.compile(optimizer='adam', loss=loss_fn, metrics=['accuracy'])
early_stop = EarlyStopping(monitor='val_loss', patience=3)
history_overfit = overfit_model.fit(X_train, y_train, validation_data=(X_test, y_test),
                                    epochs=20, callbacks=[early_stop], verbose=0)
print("Final Training Accuracy:", history_overfit.history['accuracy'][-1])
print("Final Validation Accuracy:", history_overfit.history['val_accuracy'][-1])

print("\n===== Bias vs Variance =====")
X_lin = np.linspace(0, 1, 30).reshape(-1, 1)
y_lin = np.sin(2 * np.pi * X_lin).ravel() + np.random.normal(0, 0.1, X_lin.shape[0])

poly_low = PolynomialFeatures(degree=2)
X_low = poly_low.fit_transform(X_lin)
y_low_pred = LinearRegression().fit(X_low, y_lin).predict(X_low)
bias_error = mean_squared_error(y_lin, y_low_pred)

poly_high = PolynomialFeatures(degree=15)
X_high = poly_high.fit_transform(X_lin)
y_high_pred = LinearRegression().fit(X_high, y_lin).predict(X_high)
variance_error = mean_squared_error(y_lin, y_high_pred)

print(f"Bias Error (Underfitting): {bias_error:.4f}")
print(f"Variance Error (Overfitting): {variance_error:.4f}")

plt.figure(figsize=(8,4))
plt.scatter(X_lin, y_lin, color="black", label="Data")
plt.plot(X_lin, y_low_pred, label="Low-degree fit (Bias)")
plt.plot(X_lin, y_high_pred, label="High-degree fit (Variance)")
plt.legend()
plt.title("Bias vs Variance")
plt.show()

print("\n===== Optimizer Comparison =====")
optimizers = ["SGD", "Adam", "RMSprop", "Adagrad"]
histories = {}
for opt in optimizers:
    model = Sequential([
        Input(shape=(X.shape[1],)),
        Dense(16, activation='relu'),
        Dense(output_units, activation=final_activation)
    ])
    model.compile(optimizer=opt, loss=loss_fn, metrics=['accuracy'])
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                        epochs=20, verbose=0)
    histories[opt] = history
    print(f"{opt:8s} -> Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
plt.figure(figsize=(8,5))
for opt, hist in histories.items():
    plt.plot(hist.history['val_accuracy'], label=opt)
plt.title("Optimizer Comparison (Validation Accuracy)")
plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.show()

print("\n===== Initialization Comparison =====")
initializers = {"Zeros": Zeros(), "RandomNormal": RandomNormal(),
                "GlorotUniform": GlorotUniform(), "HeNormal": HeNormal()}
histories_init = {}
for name, init in initializers.items():
    model = Sequential([
        Input(shape=(X.shape[1],)),
        Dense(16, activation='relu', kernel_initializer=init),
        Dense(output_units, activation=final_activation)
    ])
    model.compile(optimizer="adam", loss=loss_fn, metrics=['accuracy'])
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                        epochs=20, verbose=0)
    histories_init[name] = history
    print(f"{name:12s} -> Final Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")

plt.figure(figsize=(8,5))
for name, hist in histories_init.items():
    plt.plot(hist.history['val_accuracy'], label=name)
plt.title("Initialization Comparison (Validation Accuracy)")
plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.show()