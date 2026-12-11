from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import read_depth_splits, multiscale_dataset
from model import MultiscaleCNN
from train import device, evaluate_multiscale


def main():

    # (AI USED):
    project_dir = Path(__file__).resolve().parent
    checkpoint_path = project_dir / "outcomes_multiscale" / "best_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = MultiscaleCNN().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    mrl_mean = checkpoint["mrl_mean"]
    mrl_std = checkpoint["mrl_std"]
    splits = read_depth_splits(project_dir / "data" / "GSM3130435_egfp_unmod_1.csv")
    print(f"Loaded epoch {checkpoint['epoch']}")

    for name in ("validation", "high_read_test", "low_read_test"):
        dataset = multiscale_dataset(splits[name], mrl_mean, mrl_std)
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        mse, r2 = evaluate_multiscale(model, loader, mrl_std)
        print(f"{name:15} | n={len(dataset):6,d} | Pearson r^2={r2:.4f} | MSE={mse:.4f}")


if __name__ == "__main__":
    main()
