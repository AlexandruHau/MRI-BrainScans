from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, in_channels, num_classes):
        # Class inheritance from the Module class
        super(Model, self).__init__()

        # Create the convolutional, batch normalization and and pooling layers
        self.pool = nn.MaxPool2d(kernel_size = 2, stride = 2)
        self.conv1 = nn.Conv2d(in_channels = in_channels, out_channels = 12, kernel_size = (3, 3), padding = 1)
        self.bn1 = nn.BatchNorm2d(12)

        self.conv2 = nn.Conv2d(in_channels = 12, out_channels = 24, kernel_size = (3, 3), padding = 1)
        self.bn2 = nn.BatchNorm2d(24)

        self.conv3 = nn.Conv2d(in_channels = 24, out_channels = 48, kernel_size = (3, 3), padding = 1)
        self.bn3 = nn.BatchNorm2d(48)

        self.conv4 = nn.Conv2d(in_channels = 48, out_channels = 96, kernel_size = (3, 3), padding = 1)
        self.bn4 = nn.BatchNorm2d(96)

        self.fc1 = nn.Linear(96 * 14 * 14, num_classes)

    def forward(self, x):
        # Go through the 3 layers of convolution and pooling
        # Each activation occurs after convolution and before pooling
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))    
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)

        # Reshape to the first dimension - the batch size
        x = x.reshape(x.shape[0], -1)
        x = self.fc1(x)
        return x