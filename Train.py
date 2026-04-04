from torch import optim, nn, argmax, no_grad, cuda, save
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from Model import Model
from Dataset import Datasplit, Datasets
from Preprocess import PreProcess
from os import getcwd

class Training():
    def __init__(self, num_epochs, model, device, criterion, optimizer, train_loader, val_loader, test_loader):
        self.num_epochs = num_epochs
        self.model = model
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

    def fit_model(self):
        # Training start
        train_loss = 0
        accuracy = 0
        total = 0
        self.model.train()
        for train_batch in self.train_loader:
            # Network feedforward
            images = train_batch['data'].to(self.device)
            labels = train_batch['label'].to(self.device)
            scores = self.model(images)
            loss = self.criterion(scores, labels)

            # Backpropagation and gradient computation
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            train_loss += loss.item()

            # Network predictions
            predictions = argmax(scores, dim = 1)
            accuracy += (predictions == labels).sum().item()
            total += labels.size(0)

        print("Training accuracy per epoch: %.3f" % (accuracy / total))
        print("Training loss per epoch: %.3f" % (train_loss / total))

    def val_model(self):
        # Validation start
        val_loss = 0
        accuracy = 0
        total = 0
        self.model.eval()
        with no_grad():
            for val_batch in self.val_loader:
                images = val_batch['data'].to(self.device)
                labels = val_batch['label'].to(self.device)
                scores = self.model(images)
                loss = self.criterion(scores, labels)
                val_loss += loss.item()

                # Network predictions
                predictions = argmax(scores, dim = 1)
                accuracy += (predictions == labels).sum().item()
                total += labels.size(0)

            print("Validation accuracy per epoch: %.3f" % (accuracy / total))
            print("Validation loss per epoch: %.3f" % (val_loss / total))

    def save_model(self):
        save(self.model.state_dict(), "model.pth")

def main():
    # Model parameters
    device = "cuda" if cuda.is_available() else "cpu"
    model = Model(3, 2).to(device)
    num_epochs = 15
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001) 
    
    # Data pre-processing
    pre_process = PreProcess()
    pre_process.data_augmentation()
    pre_process.write_file(pre_process.data_files.train_paths, pre_process.data_files.train_labels, "train_file.txt")
    pre_process.write_file(pre_process.data_files.val_paths, pre_process.data_files.val_labels, "val_files.txt")
    pre_process.write_file(pre_process.data_files.test_paths, pre_process.data_files.test_labels, "test_files.txt")
    train_loader, val_loader, test_loader = pre_process.generate_dataloaders()

    # Training class implemented
    train_model = Training(num_epochs, model, device, criterion, optimizer, train_loader, val_loader, test_loader)
    for epoch in range(num_epochs):
        print("Epoch: %i" % epoch)
        train_model.fit_model()
        train_model.val_model()
    train_model.save_model()

main()