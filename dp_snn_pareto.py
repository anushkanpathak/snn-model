import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

import snntorch as snn
from snntorch import surrogate
from snntorch import functional as SF
from snntorch import utils

import optuna
import pandas as pd
import matplotlib.pyplot as plt
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ----------------------------
# Dataset
# ----------------------------

transform = transforms.Compose([
    transforms.ToTensor()
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

# ----------------------------
# Model Config
# ----------------------------

num_inputs = 784
num_hidden = 256
num_outputs = 10

learning_rate = 1e-3
num_epochs = 1

spike_grad = surrogate.fast_sigmoid()

results = []

# ----------------------------
# Model
# ----------------------------

def create_model(beta):

    model = nn.Sequential(

        nn.Flatten(),

        nn.Linear(
            num_inputs,
            num_hidden
        ),

        snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            init_hidden=True
        ),

        nn.Linear(
            num_hidden,
            num_outputs
        ),

        snn.Leaky(
            beta=beta,
            spike_grad=spike_grad,
            init_hidden=True,
            output=True
        )

    ).to(device)

    return model

# ----------------------------
# Forward Pass
# ----------------------------

def forward_pass(model, data, T):

    utils.reset(model)

    spike_record = []

    for step in range(T):

        spk_out, mem_out = model(data)

        spike_record.append(spk_out)

    return torch.stack(spike_record)

# ----------------------------
# Loss
# ----------------------------

loss_fn = SF.ce_rate_loss()

# ----------------------------
# Optuna Objective
# ----------------------------

def objective(trial):

    T = trial.suggest_int(
        "T",
        10,
        50
    )

    beta = trial.suggest_float(
        "beta",
        0.7,
        0.95
    )

    noise = trial.suggest_float(
        "noise",
        0.1,
        2.0
    )

    print("\n" + "=" * 50)
    print(
        f"Trial {trial.number+1}"
        f" | T={T}"
        f" | beta={beta:.4f}"
        f" | noise={noise:.4f}"
    )
    print("=" * 50)

    model = create_model(beta)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    total_loss = 0

    model.train()

    for epoch in range(num_epochs):

        for data, targets in train_loader:

            data = data.to(device)
            targets = targets.to(device)

            # simulate privacy noise
            noisy_data = data + (
                torch.randn_like(data) * noise * 0.01
            )

            spike_output = forward_pass(
                model,
                noisy_data,
                T
            )

            loss = loss_fn(
                spike_output,
                targets
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # ------------------------
    # Validation
    # ------------------------

    model.eval()

    total_correct = 0
    total_samples = 0

    with torch.no_grad():

        for data, targets in val_loader:

            data = data.to(device)
            targets = targets.to(device)

            spike_output = forward_pass(
                model,
                data,
                T
            )

            spike_counts = spike_output.sum(dim=0)

            predicted = spike_counts.argmax(dim=1)

            total_correct += (
                predicted == targets
            ).sum().item()

            total_samples += targets.size(0)

    accuracy = (
        total_correct /
        total_samples
    ) * 100

    results.append({

        "trial": trial.number + 1,
        "T": T,
        "beta": beta,
        "noise": noise,
        "accuracy": accuracy,
        "loss": avg_loss

    })

    print(
        f"Accuracy = {accuracy:.2f}%"
    )

    print(
        f"Loss = {avg_loss:.4f}"
    )

    return accuracy

# ----------------------------
# Bayesian Optimization
# ----------------------------

study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=10
)

print("\nBest Parameters")
print(study.best_params)

print(
    f"Best Accuracy = "
    f"{study.best_value:.2f}%"
)

# ----------------------------
# Save Results
# ----------------------------

new_df = pd.DataFrame(results)

excel_file = "results.xlsx"

if os.path.exists(excel_file):

    old_df = pd.read_excel(
        excel_file
    )

    final_df = pd.concat(
        [old_df, new_df],
        ignore_index=True
    )

else:

    final_df = new_df

final_df.to_excel(
    excel_file,
    index=False
)

print("\nResults saved to results.xlsx")

# ----------------------------
# Pareto Front
# ----------------------------

plt.figure(figsize=(8,5))

plt.scatter(
    final_df["noise"],
    final_df["accuracy"]
)

plt.xlabel("Privacy (Noise)")
plt.ylabel("Accuracy")

plt.title(
    "Privacy-Utility Pareto Front"
)

plt.grid(True)

plt.show()