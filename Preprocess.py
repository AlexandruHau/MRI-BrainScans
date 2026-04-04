from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from matplotlib import pyplot as plt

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

    def write_file(self, path_list, label_list, string_name):
        class_dictionary = dict(zip(path_list, label_list))
        with open(string_name, 'w') as f:
            for path in path_list:
                f.write("%s %i \n" % (path, class_dictionary[path]))
        
    def generate_dataloaders(self):
        self.train_dataset = Datasets(self.data_files.train_paths, self.data_files.train_labels, self.train_transform)
        self.val_dataset = Datasets(self.data_files.val_paths, self.data_files.val_labels, self.val_transform)
        self.test_dataset = Datasets(self.data_files.test_paths, self.data_files.test_labels, self.val_transform)

        self.train_loader = DataLoader(self.train_dataset, batch_size = 16, shuffle = True)
        self.val_loader = DataLoader(self.val_dataset, batch_size = 16, shuffle = False)
        self.test_loader = DataLoader(self.test_dataset, batch_size = 16, shuffle = False)
        return self.train_loader, self.val_loader, self.test_loader

    def displayData(self):
        # Create the iterable object and get the next item from batch
        data_iterator = iter(self.train_dataLoader)
        images, _ = next(data_iterator)

        # Select only one image from the whole batch and plot it
        # Convert (C, H, W) -> (H, W, C)
        data_plot = images[3].detach().cpu().numpy().transpose(1, 2, 0)
        print(data_plot.shape)
        plt.imshow(data_plot)
        plt.show()