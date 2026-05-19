import os
import time
import numpy as np
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# =========================
# DATASET (Using Pre-Extracted Cache)
# =========================
class PoseVideoDataset(Dataset):
    def __init__(self, root_dir, seq_len=20, step=1):
        self.root_dir = Path(root_dir)
        self.seq_len = seq_len
        self.step = step

        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.sequences = []
        self.labels = []

        print("\n[INFO] Classes found:", self.classes)

        for cls in self.classes:
            cls_idx = self.class_to_idx[cls]
            npy_files = list((self.root_dir / cls).glob("*.npy"))
            print(f"Loading {len(npy_files)} files for class '{cls}'...")
            
            for p in npy_files:
                seq_data = np.load(str(p))  # Shape: (num_frames, 66)
                num_frames = seq_data.shape[0]

                # Generate sliding windows of length seq_len
                if num_frames >= seq_len:
                    for i in range(0, num_frames - seq_len + 1, self.step):
                        window = seq_data[i : i + seq_len]
                        self.sequences.append(window)
                        self.labels.append(cls_idx)
                else:
                    # Pad sequence if the video was too short
                    pad_len = seq_len - num_frames
                    padded = np.vstack([seq_data, np.zeros((pad_len, 66))])
                    self.sequences.append(padded)
                    self.labels.append(cls_idx)

        print(f"[INFO] Generated {len(self.sequences)} sliding window samples of size {seq_len}.")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        seq = self.sequences[index]
        label = self.labels[index]
        return torch.tensor(seq, dtype=torch.float32), label


# =========================
# MODEL
# =========================
class PoseLSTM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=66,
            hidden_size=128,
            num_layers=2,
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]  # last frame
        return self.fc(out)


# =========================
# TRAINING
# =========================
def train(cache_dir, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset from the pre-extracted cache directory
    dataset = PoseVideoDataset(cache_dir)

    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty! Did you run pre_extract_features.py first?")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    model = PoseLSTM(len(dataset.classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    best_val = 0
    os.makedirs(output_dir, exist_ok=True)

    for epoch in range(12):  # Train for 12 epochs
        print(f"\n[RUN] Epoch {epoch+1}/12")
        start = time.time()

        # TRAIN
        model.train()
        total, correct = 0, 0

        for seq, labels in train_loader:
            seq, labels = seq.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(seq)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()

        train_acc = 100 * correct / total

        # VALIDATION
        model.eval()
        v_total, v_correct = 0, 0

        print("\n[EVAL] Validation Predictions:")
        with torch.no_grad():
            batch_count = 0
            for seq, labels in val_loader:
                seq, labels = seq.to(device), labels.to(device)

                outputs = model(seq)
                _, pred = outputs.max(1)

                # Print first few samples to monitor training progress
                if batch_count < 3:
                    print(f"  Sample Pred: {dataset.classes[pred[0]]} | True: {dataset.classes[labels[0]]}")
                    batch_count += 1

                v_total += labels.size(0)
                v_correct += pred.eq(labels).sum().item()

        val_acc = 100 * v_correct / v_total

        print("\n[SUMMARY]")
        print(f"  Train Acc: {train_acc:.2f}%")
        print(f"  Val Acc: {val_acc:.2f}%")
        print(f"  Time: {time.time()-start:.2f}s")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": dataset.classes
                },
                os.path.join(output_dir, "best_model.pt")
            )
            print("[SAVE] Best model saved!")

    print("\n[COMPLETE] Training Complete. Best Val Acc:", best_val)


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    train("keypoints_cache", "models")
