"""
This will define the CNN
"""
import torch
from torch import nn



# Original CNN class (NO AI USED)

class CNN(nn.Module):
    def __init__(self):

        super().__init__()

        self.padding = nn.ConstantPad1d((3, 4), 0)

        self.conv1 = nn.Conv1d(in_channels=4, out_channels=120, kernel_size=8)
        self.conv2 = nn.Conv1d(in_channels=120, out_channels=120, kernel_size=8)
        self.conv3 = nn.Conv1d(in_channels=120, out_channels=120, kernel_size=8)

        self.relu = nn.ReLU()

        self.fcl = nn.Linear(6000, 40)

        self.dropout = nn.Dropout(0.2)

        self.ll = nn.Linear(40, 1)

        self.fc_relu = nn.LeakyReLU(negative_slope=0.01)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:

        # Layer 1: conv1 + ReLU
        output_vals = self.padding(batch)
        output_vals = self.conv1(output_vals)
        output_vals = self.relu(output_vals)

        # Layer 2: conv2 + ReLU
        output_vals = self.padding(output_vals)
        output_vals = self.conv2(output_vals)
        output_vals = self.relu(output_vals)

        # Layer 3: conv3 + ReLU
        output_vals = self.padding(output_vals)
        output_vals = self.conv3(output_vals)
        output_vals = self.relu(output_vals)

        # Flatten:
        output_vals = torch.flatten(output_vals, start_dim=1)

        # Fully connected layer:
        output_vals = self.fcl(output_vals)
        output_vals = self.fc_relu(output_vals)

        # Dropout:
        output_vals = self.dropout(output_vals)

        # Linear layer:
        output_vals = self.ll(output_vals)

        return output_vals


# Optimized CNN (NO AI USED) (Evan's model)

class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):

        super().__init__()

        padding = 2 * dilation

        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, dilation=dilation, padding=padding)

        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)

        self.gelu = nn.GELU()

        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        out = self.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(self.bn2(self.conv2(out)))

        return self.gelu(out + x)

class MultiscaleCNN(nn.Module):
    def __init__(self):

        super().__init__()

        self.conv3 = nn.Conv1d(4, 64, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(4, 64, kernel_size=7, padding=3)
        self.conv11 = nn.Conv1d(4, 64, kernel_size=11, padding=5)

        self.merge = nn.Conv1d(192, 128, kernel_size=1)
        self.bn = nn.BatchNorm1d(128)
        self.gelu = nn.GELU()

        self.block1 = ResidualBlock(128, dilation=1)
        self.block2 = ResidualBlock(128, dilation=2)
        self.block3 = ResidualBlock(128, dilation=4)

        self.fc1 = nn.Linear(6400, 128)
        self.fc2 = nn.Linear(128, 32)

        self.dropout = nn.Dropout(0.2)

        self.mrl_head = nn.Linear(32, 1)
        self.fraction_head = nn.Linear(32, 14)


    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        short = self.gelu(self.conv3(batch))
        medium = self.gelu(self.conv7(batch))
        long = self.gelu(self.conv11(batch))

        combined = torch.cat((short, medium, long), dim=1)
        merged = self.merge(combined)

        x = self.gelu(self.bn(merged))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = torch.flatten(x, start_dim=1)

        x = self.dropout(self.gelu(self.fc1(x)))

        x = self.gelu(self.fc2(x))

        mrl = self.mrl_head(x).squeeze(1)
        fraction_scores = self.fraction_head(x)

        return mrl, fraction_scores