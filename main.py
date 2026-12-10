from data import read_utr_mrl, encode_sequence, assign_data, data_to_tensors, split_to_tensors, read_depth_splits
from train import run_epochs, evaluate_metrics, OUTCOMES_DIR
from analysis import analyze
from model import CNN
from torch.utils.data import DataLoader
from pathlib import Path
import time
import torch
import numpy as np

def main():

    ### To run:
        # "python main.py" to run both the original CNN and the Optimized CNN
        # "python evaluate.py" to see the validation/high-read/low-read results for optimized CNN


    # (NO AI USED):

    # Training original on original data split

    ### Running on GPU

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")


    ### Data

    seq_dict = read_utr_mrl("data/GSM3130435_egfp_unmod_1.csv")
    arrays = encode_sequence(seq_dict)
    training, analyzing, testing = assign_data(arrays)


    ### Training and Analyzing

    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    training_tensors = data_to_tensors(training)
    analyzing_tensors = data_to_tensors(analyzing)

    run_epochs(model, optimizer, training_tensors, analyzing_tensors, num_epochs=10)


    ### Testing

    testing_tensors = data_to_tensors(testing)

    weights = torch.load(OUTCOMES_DIR/"best_model.pth")

    model.load_state_dict(weights)

    test_mse, test_r2 = evaluate_metrics(model, testing_tensors)

    print(f"Original CNN test MSE: {test_mse:.4f}")
    print(f"Original CNN r^2: {test_r2:.4f}")\



    # Training original on optimized data set

    from data import read_depth_splits

    splits = read_depth_splits("data/GSM3130435_egfp_unmod_1.csv")

    training_split = splits["training"]
    validation_split = splits["validation"]

    read_training = split_to_tensors(training_split)
    read_validation = split_to_tensors(validation_split)

    torch.manual_seed(42)

    read_model = CNN().to(device)

    read_optimizer = torch.optim.Adam(read_model.parameters(), lr=0.001)

    read_output = Path(__file__).parent/"outcomes_original_read_depth"

    run_epochs(read_model, read_optimizer, read_training, read_validation, num_epochs = 10, output_dir = read_output)

    # (AI USED):

    best_weights = torch.load(
        read_output / "best_model.pth",
        map_location=device,
        weights_only=True,
    )
    read_model.load_state_dict(best_weights)

    for name in ("high_read_test", "validation", "low_read_test"):
        if name == "validation":
            tensors = read_validation
        else:
            tensors = split_to_tensors(splits[name])

        mse, r2 = evaluate_metrics(read_model, tensors)
        print(f"Original CNN | {name:15} | n={len(tensors[1]):,} | MSE={mse:.4f} | R²={r2:.4f}")



    # (AI USED):

    # Training optimized on optimized data split

    from torch.utils.data import DataLoader

    from data import read_depth_splits, multiscale_dataset
    from model import MultiscaleCNN
    from train import device, train_multiscale_epoch, evaluate_multiscale

    torch.manual_seed(42)

    splits = read_depth_splits("data/GSM3130435_egfp_unmod_1.csv")
    training = splits["training"]
    rl = training["rl"]
    mrl_mean = float(rl.mean())
    mrl_std = float(rl.std(ddof=0))
    training_data = multiscale_dataset(training, mrl_mean, mrl_std)
    validation_data = multiscale_dataset(splits["validation"], mrl_mean, mrl_std)
    training_loader = DataLoader(training_data, batch_size=256, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=256, shuffle=False)
    model = MultiscaleCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    outcomes_dir = Path(__file__).resolve().parent / "outcomes_multiscale"
    outcomes_dir.mkdir(exist_ok=True)
    checkpoint_path = outcomes_dir / "best_model.pth"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    best_r2 = -float("inf")
    best_mse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, 31):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss = train_multiscale_epoch(model, training_loader, optimizer)
        val_mse, val_r2 = evaluate_multiscale(model, validation_loader, mrl_std)
        print(
            f"Epoch {epoch:2d} | LR {learning_rate:.6f} | "
            f"Train loss {train_loss:.4f} | Validation MSE {val_mse:.4f} | "
            f"Validation Pearson r^2 {val_r2:.4f}",
            flush=True,
            )

        if val_r2 > best_r2 or (val_r2 == best_r2 and val_mse < best_mse):
            best_r2 = val_r2
            best_mse = val_mse
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_r2": val_r2,
                "val_mse": val_mse,
                "mrl_mean": mrl_mean,
                "mrl_std": mrl_std,
                },
                checkpoint_path,
            )
            print("Saved best model.", flush=True)

        else:
            epochs_without_improvement += 1

        scheduler.step(val_r2)

        if epochs_without_improvement >= 5:
            print("Stopping after 5 epochs without improvement.")
            break

    print(f"Best epoch: {best_epoch} | Validation Pearson r2: {best_r2:.4f}")
    print(f"Checkpoint: {checkpoint_path}")



if __name__ == "__main__":
    main()