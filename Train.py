from torch import optim, nn, argmax, no_grad, cuda, save
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from Model import Model
from Dataset import Datasplit, Datasets
from os import getcwd

class PreProcess():
    def __init__(self):
        self.data_files = Datasplit() 
        self.train_dataset = None
        self.val_dataset = None 
        self.test_dataset = None  
        self.train_loader = None
        self.val_loader = None 
        self.test_loader = None

        self.train_transform = transforms.Compose([transforms.ToPILImage(),
                                    transforms.Resize(255),
                                    transforms.RandomResizedCrop(224, scale = (0.7, 1.0)),
                                    transforms.RandomHorizontalFlip(),
                                    transforms.RandomRotation(15),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])])
    
        self.val_transform = transforms.Compose([transforms.ToPILImage(),
                                    transforms.Resize(255),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])])
    
    def data_augmentation(self):
        self.data_files.delete_files()
        self.data_files.generate_data_paths()
        self.data_files.datasplit()
        self.data_files.augmentation()

        # Save the data paths and labels for each subtype
        with open('train_file_paths.txt', 'w') as f_train:
            f_train.write(self.data_files.train_paths + "\n")
        with open('val_file_paths.txt', 'w') as f_val:
            f_val.write(self.data_files.val_paths + "\n")
        with open('test_file_paths.txt', 'w') as f_test:
            f_test.write(self.data_files.test_paths + "\n")       
        with open('train_labels.txt', 'w') as l_train:
            l_train.write(self.data_files.train_labels + "\n")
        with open('val_labels.txt', 'w') as l_val:
            l_val.write(self.data_files.val_labels + "\n")
        with open('test_labels.txt', 'w') as l_test:
            l_test.write(self.data_files.test_labels + "\n")

        print("Training: ")
        for train_file in self.data_files.train_paths:
            print(train_file)

        print("Validation: ")
        for val_file in self.data_files.val_paths:
            print(val_file)

        print("Testing: ")
        for test_file in self.data_files.test_paths:
            print(test_file)
        
    def generate_dataloaders(self):
        self.train_dataset = Datasets(self.data_files.train_paths, self.data_files.train_labels, self.train_transform)
        self.val_dataset = Datasets(self.data_files.val_paths, self.data_files.val_labels, self.val_transform)
        self.test_dataset = Datasets(self.data_files.test_paths, self.data_files.test_labels, self.val_transform)

        self.train_loader = DataLoader(self.train_dataset, batch_size = 16, shuffle = True)
        self.val_loader = DataLoader(self.val_dataset, batch_size = 16, shuffle = False)
        self.test_loader = DataLoader(self.test_dataset, batch_size = 16, shuffle = False)

def pre_process(train_transform, val_transform):
    data_files = Datasplit()
    data_files.delete_files()
    data_files.generate_data_paths()
    data_files.datasplit()
    data_files.augmentation()

    train_dataset = Datasets(data_files.train_paths, data_files.train_labels, train_transform)
    val_dataset = Datasets(data_files.val_paths, data_files.val_labels, val_transform)
    test_dataset = Datasets(data_files.test_paths, data_files.test_labels, val_transform)

    train_loader = DataLoader(train_dataset, batch_size = 16, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = 16, shuffle = False)
    test_loader = DataLoader(test_dataset, batch_size = 16, shuffle = False)

    print("Training: ")
    for train_file in data_files.train_paths:
        print(train_file)

    print("Validation: ")
    for val_file in data_files.val_paths:
        print(val_file)

    print("Testing: ")
    for test_file in data_files.test_paths:
        print(test_file)

    return train_loader, val_loader, test_loader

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
        self.model.train()
        accuracy = 0
        total = 0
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

    def eval_model(self):
        test_loss = 0
        accuracy = 0
        total = 0
        self.model.eval()
        with no_grad():
            for test_batch in self.test_loader:
                if(test_batch is None) : continue
                # Network feedforward
                images = test_batch['data'].to(self.device)
                labels = test_batch['label'].to(self.device)
                scores = self.model(images)
                loss = self.criterion(scores, labels)
                test_loss += loss.item()

                # Network predictions
                predictions = argmax(scores, dim = 1)
                accuracy += (predictions == labels).sum().item()
                total += labels.size(0)

            print("Test accuracy: %.3f" % (accuracy / total))
            print("Test loss: %.3f" % (test_loss / total))

    def save_model(self):
        save(self.model.state_dict(), "model.pth")

def main():
    # Model parameters
    device = "cuda" if cuda.is_available() else "cpu"
    model = Model(3, 2).to(device)
    num_epochs = 19
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001) 
    train_transform = transforms.Compose([transforms.ToPILImage(),
                                    transforms.Resize(255),
                                    transforms.RandomResizedCrop(224, scale = (0.7, 1.0)),
                                    transforms.RandomHorizontalFlip(),
                                    transforms.RandomRotation(15),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])])
    
    val_transform = transforms.Compose([transforms.ToPILImage(),
                                    transforms.Resize(255),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5])])
    
    # Data pre-processing
    train_loader, val_loader, test_loader = pre_process(train_transform, val_transform)

    # Training class implemented
    train_model = Training(num_epochs, model, device, criterion, optimizer, train_loader, val_loader, test_loader)
    for epoch in range(num_epochs):
        print("Epoch: %i" % epoch)
        train_model.fit_model()
        train_model.val_model()
    train_model.save_model()

main()