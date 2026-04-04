from torch import nn
import torch.nn.functional as F
import yaml

with open('configs.yaml', 'r') as f:
    data = yaml.load(f, Loader=yaml.SafeLoader)
    params = data['model']

class Model(nn.Module):
    def __init__(self, in_channels, num_classes):
        # Class inheritance from the Module class
        super(Model, self).__init__()

        # Create the convolutional, batch normalization and and pooling layers
        self.pool = nn.MaxPool2d(kernel_size = params['kernel_pool'], stride = params['stride'])
        self.conv1 = nn.Conv2d(in_channels = in_channels,
                               out_channels = params['out_1'],
                               kernel_size = (params['kernel_conv'], params['kernel_conv']),
                               padding = params['padding'])
        self.bn1 = nn.BatchNorm2d(params['out_1'])

        self.conv2 = nn.Conv2d(in_channels = params['out_1'],
                               out_channels = params['out_2'],
                               kernel_size = (params['kernel_conv'], params['kernel_conv']),
                               padding = params['padding'])
        self.bn2 = nn.BatchNorm2d(params['out_2'])

        self.conv3 = nn.Conv2d(in_channels = params['out_2'],
                               out_channels = params['out_3'],
                               kernel_size = (params['kernel_conv'], params['kernel_conv']),
                               padding = params['padding'])
        self.bn3 = nn.BatchNorm2d(params['out_3'])

        self.conv4 = nn.Conv2d(in_channels = params['out_3'],
                               out_channels = params['out_4'],
                               kernel_size = (params['kernel_conv'], params['kernel_conv']),
                               padding = params['padding'])
        self.bn4 = nn.BatchNorm2d(params['out_4'])

        self.fc1 = nn.Linear(params['out_4'] * 14 * 14, num_classes)

    def forward(self, x):
        # Go through the 4 layers of convolution and pooling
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