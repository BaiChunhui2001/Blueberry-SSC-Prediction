import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path("Blueberry-SSC-Prediction")
TARGET = "可溶性固形物含量（%）"
WEIGHT = ROOT / "weight.pth"
OUTPUT = ROOT / "MS_CBAM_2DCNN_metrics.csv"


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("SpatialAttention kernel_size must be 3 or 7")
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv1(y))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=4, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch_list):
        super().__init__()
        if len(out_ch_list) != 4:
            raise ValueError("out_ch_list must contain 4 elements")
        self.conv1 = nn.Conv2d(in_ch, out_ch_list[0], kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(in_ch, out_ch_list[1], kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_ch, out_ch_list[2], kernel_size=5, padding=2)
        self.conv7 = nn.Conv2d(in_ch, out_ch_list[3], kernel_size=7, padding=3)
        self.bn = nn.BatchNorm2d(sum(out_ch_list))
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        out = torch.cat([self.conv1(x), self.conv3(x), self.conv5(x), self.conv7(x)], dim=1)
        return self.pool(self.relu(self.bn(out)))


class CNN2D_MultiScale_CBAM(nn.Module):
    def __init__(self, grid_size):
        super().__init__()
        self.layer1 = MultiScaleConvBlock(1, [2, 2, 2, 2])
        self.layer2 = MultiScaleConvBlock(8, [4, 4, 4, 4])
        self.cbam = CBAM(16, ratio=4, kernel_size=7)
        self.flatten = nn.Flatten()
        reduced_size = grid_size // 4
        self.fc_input_dim = 16 * reduced_size * reduced_size
        self.fc = nn.Sequential(nn.Linear(self.fc_input_dim, 64), nn.ReLU(),
                                nn.Dropout(0.5), nn.Linear(64, 1))

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.cbam(x)
        return self.fc(self.flatten(x))


def to_grid(x, grid_size):
    needed = grid_size * grid_size - x.shape[1]
    if needed > 0:
        x = np.pad(x, ((0, 0), (0, needed)), mode="constant", constant_values=0)
    return x.reshape(len(x), 1, grid_size, grid_size).astype(np.float32)


def get_state_dict(loaded):
    if not isinstance(loaded, dict):
        raise TypeError("权重文件不是state_dict/checkpoint字典")
    for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
        if key in loaded and isinstance(loaded[key], dict):
            loaded = loaded[key]
            break
    if not loaded or not all(isinstance(k, str) for k in loaded):
        raise ValueError("未找到模型state_dict")
    if all(k.startswith("module.") for k in loaded):
        loaded = {k[len("module."):]: v for k, v in loaded.items()}
    return loaded


def load_dataset(path, bands=None):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if TARGET not in df.columns:
        raise ValueError(f"{path.name}: missing target column {TARGET}")

    columns = [c for c in df.columns if c != TARGET]
    for c in columns:
        try:
            if not np.isfinite(float(c)):
                raise ValueError
        except ValueError:
            raise ValueError(f"{path.name}: invalid wavelength column {c!r}")

    if bands is None:
        bands = columns
    elif set(columns) != set(bands):
        missing = [c for c in bands if c not in columns]
        extra = [c for c in columns if c not in bands]
        raise ValueError(f"{path.name}: wavelength mismatch; missing={missing}, extra={extra}")

    x = df.loc[:, bands].to_numpy(dtype=np.float64)
    y = df[TARGET].to_numpy(dtype=np.float64)
    if len(y) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"{path.name}: invalid data")
    if np.std(y, ddof=1) == 0:
        raise ValueError(f"{path.name}: constant SSC values")
    return x, y, bands


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_cal, y_cal, bands = load_dataset(ROOT / "Calibration set.csv")
    x_pred, y_pred, _ = load_dataset(ROOT / "Prediction set.csv", bands)
    x_add, y_add, _ = load_dataset(ROOT / "Additional evaluation set.csv", bands)

    scaler_X = StandardScaler().fit(x_cal)
    scaler_y = StandardScaler().fit(y_cal.reshape(-1, 1))
    grid = math.ceil(math.sqrt(len(bands)))
    print(f"Device: {device}, features: {len(bands)}, grid: {grid} x {grid}")
    if len(bands) != 256:
        print("Warning: feature count differs from 256. Verify the original training wavelengths and order before interpreting the metrics.")

    model = CNN2D_MultiScale_CBAM(grid).to(device)
    try:
        checkpoint = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(WEIGHT, map_location="cpu")
    model.load_state_dict(get_state_dict(checkpoint), strict=True)
    model.eval()

    datasets = [
        ("Calibration set", x_cal, y_cal),
        ("Prediction set", x_pred, y_pred),
        ("Additional evaluation set", x_add, y_add),
    ]
    rows = []
    with torch.inference_mode():
        for name, x, y in datasets:
            tensor = torch.from_numpy(to_grid(scaler_X.transform(x), grid)).to(device)
            scaled = model(tensor).cpu().numpy().reshape(-1, 1)
            pred = scaler_y.inverse_transform(scaled).ravel()
            rmse = float(np.sqrt(mean_squared_error(y, pred)))
            rows.append({
                "Dataset": name,
                "R2": float(r2_score(y, pred)),
                "RMSE": rmse,
                "RPD": float(np.std(y, ddof=1) / rmse) if rmse > 0 else float("inf"),
            })

    result = pd.DataFrame(rows, columns=["Dataset", "R2", "RMSE", "RPD"])
    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig", float_format="%.8f")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
