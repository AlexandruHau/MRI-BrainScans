from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from cv2 import imread, imwrite, add
import numpy as np
import os

# Approach!! Add the pre-processing augmentation only to the training data
# Leave the validation and test data untouched

# Class for generating the path files for training, validation
# and test data
class Datasplit():
    def __init__(self, mean = 0.5):
        self.dir = os.path.join(os.getcwd(), 'brain_tumor_dataset')
        self.data_paths = []
        self.data_labels = []
        self.train_paths = []
        self.train_labels = []
        self.val_paths = []
        self.val_labels = []
        self.test_paths = []
        self.test_labels = []
        self.synthetic_paths = []
        self.synthetic_labels = []
        self.mean = mean

    # Generate the path files for the images and labels
    def generate_data_paths(self):
        map_labels = {'no' : 0, 'yes' : 1}
        for arg in ['yes', 'no']:
            arg_path = os.path.join(self.dir, arg)
            for image_file in os.listdir(arg_path):
                image_path = os.path.join(arg_path, image_file)
                self.data_paths.append(image_path)
                self.data_labels.append(map_labels[arg])
    
    # Split the data into training, validation and test datasets
    def datasplit(self):
        X, self.test_paths, y, self.test_labels = train_test_split(self.data_paths, self.data_labels, test_size = 0.2, random_state = 42)
        self.train_paths, self.val_paths, self.train_labels, self.val_labels = train_test_split(X, y, test_size = 0.2, random_state = 42)

    # Implement augmentation data solely for the training dataset
    # Add noise to the images and eventually rotation
    def augmentation(self):
        class_dictionary = dict(zip(self.train_paths, self.train_labels))
        for path in self.train_paths:
            image = imread(path)
            print(path)
            if image is None : continue 

            for sigma in range(4, 10): 

                sigma = sigma * 0.2
                noise = np.random.normal(self.mean, sigma, image.shape).astype(np.uint8)
                noisy_image = add(image, noise)
                noisy_path = os.path.join(os.path.dirname(path), "Noise %.2f %s" % (sigma, os.path.basename(path)))

                # Check if the image already exists - no need for double save
                if os.path.exists(noisy_path): continue

                imwrite(noisy_path, noisy_image)
                self.synthetic_paths.append(noisy_path)
                self.synthetic_labels.append(class_dictionary[path])

        self.train_paths.extend(self.synthetic_paths)
        self.train_labels.extend(self.synthetic_labels)

    def delete_files(self):
        for arg in ['yes', 'no']:
            arg_path = os.path.join(self.dir, arg)
            noisy_folder = os.path.join(arg_path, 'noisy_images')
            os.makedirs(noisy_folder, exist_ok = True)
            for image_file in os.listdir(arg_path):
                image_path = os.path.join(arg_path, image_file)
                if("Noise" in image_path): 
                    os.remove(image_path)
                    print("Deleted: %s" % image_path)

# Class from generating PyTorch DataLoader object from
# the path files
class Datasets(Dataset):
    def __init__(self, data_path, label, transform):
        self.transform = transform
        self.data_path = data_path
        self.label_path = label

    def __len__(self) : return len(self.data_path)

    def __getitem__(self, id):
        image = imread(self.data_path[id])
        if(self.transform) : image = self.transform(image)

        label = self.label_path[id]

        return {"data" : image, "label" : label}