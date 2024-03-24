

# librairie

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms,io
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, SubsetRandomSampler
from timeit import default_timer as timer
import os
import numpy as np
from PIL import Image
import PIL.ImageOps    
import matplotlib.pyplot as plt

start = timer()
# ...



# def nb epoche 

nb_epoche = 1
log_interval = 10
save_path = 'app/models/saves/modelMNIST.pth'

# def du reseau

class Net(nn.Module):
    
    def __init__(self):
        super(Net, self).__init__()
        # Couche de convolution 1 : 1 canal d'entrée, 32 canaux de sortie, noyau de taille 3x3, pas de 1
        self.conv1 = nn.Conv2d(1, 128, 3, 1)
        
        # Couche de convolution 2 : 32 canaux d'entrée, 64 canaux de sortie, noyau de taille 3x3, pas de 1
        self.conv2 = nn.Conv2d(128, 64, 3, 1)
        
        # Couche de dropout 1 : désactive aléatoirement 25% des neurones pendant l'entraînement
        self.dropout1 = nn.Dropout(0.25)
        
        # Couche de dropout 2 : désactive aléatoirement 50% des neurones pendant l'entraînement
        self.dropout2 = nn.Dropout(0.5)
        
        # Couche entièrement connectée 1 : 9216 entrées, 128 sorties
        self.fc1 = nn.Linear(9216, 128)
        
        # Couche entièrement connectée 2 : 128 entrées, 10 sorties (nombre de classes dans la classification)
        self.fc2 = nn.Linear(128, 50)
        
        
        self.fc3 = nn.Linear(50, 50)
        self.fc4 = nn.Linear(50, 10)


    def forward(self, x):
        # Première couche de convolution suivie de la fonction d'activation ReLU
        x = self.conv1(x)
        x = F.relu(x)
    
        # Deuxième couche de convolution suivie de la fonction d'activation ReLU
        x = self.conv2(x)
        x = F.relu(x)
    
        # Opération de max pooling pour réduire la dimension spatiale
        x = F.max_pool2d(x, 2)
    
        # Couche de dropout pour la régularisation
        x = self.dropout1(x)
    
        # Aplatir les données pour les passer à travers les couches entièrement connectées
        x = torch.flatten(x, 1)
    
        # Première couche entièrement connectée suivie de la fonction d'activation ReLU
        x = self.fc1(x)
        x = F.relu(x)
    
        # Deuxième couche de dropout pour la régularisation
        x = self.dropout2(x)
    
        # Deuxième couche entièrement connectée
        x = self.fc2(x)
        x = F.relu(x)
        
        x = self.fc3(x)
        x = F.relu(x)
        
        x = self.fc4(x)
    
        # Application de la fonction log_softmax pour obtenir des probabilités normalisées
        output = F.log_softmax(x, dim=1)
    
        # Retourne les sorties du réseau
        return output
    def sauvegardeReseau(self,path):
        print("sauvegarde du modéle")
        torch.save({
                'model_state_dict':self.state_dict()
                    },path)

    def importerReseau(self,path):
        checkpoint = torch.load(save_path)
        self.load_state_dict(checkpoint['model_state_dict'])
        
    
    
def train(model, device, train_loader, optimizer, epoche):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoche, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            
        


def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
    
    
    
def create_normalized_tensor_from_png(png_path):
    # Open the PNG image
    image = Image.open(png_path).convert('L')  # 'L' mode converts to grayscale
    image.show()
    # Convert the image to a NumPy array
    image_array = np.array(image, dtype=np.float32)
    # Convert the NumPy array to a PyTorch tensor
    normalized_tensor = torch.from_numpy(image_array)

    # Add a batch dimension (assumed to be the first dimension)
    normalized_tensor = normalized_tensor.unsqueeze(0)

    # Apply the ToTensor transformation
    to_tensor = transforms.ToTensor()
    normalized_tensor = to_tensor(normalized_tensor)

    return normalized_tensor



def prediction(path):
    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available()

    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device detected :",device)

    # test mode
    model = Net().to(device)
    model.importerReseau(save_path)
    
    # test une image
    model.eval()
    
    image_path = path  # Replace with the path to your 28x28 PNG image
    
    image = Image.open(image_path).convert('L')  # Convert to grayscale
    
    image = PIL.ImageOps.invert(image)
    
    image = image.resize((28,28))
    
    image.show()
    # Apply the same transformations as during training
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    
    # Apply transformations to the image
    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
    
    # If available, move the input tensor to GPU
    input_tensor = input_tensor.to(device)
    
    # Make predictions
    with torch.no_grad():
        output = model(input_tensor)
    
    # Get the predicted class
    predicted_class = torch.argmax(output).item()

    print("Predicted Class:", predicted_class)
    
   
    # Convert the output tensor to probabilities using softmax
    probs = F.softmax(output, dim=1)[0].cpu().numpy()
    
    # Convert the output tensor to probabilities using softmax
    probs = F.softmax(output, dim=1)[0].cpu().numpy()
    
    # Get the class labels (replace with your actual class labels)
    class_labels = [str(i) for i in range(len(probs))]  # Example: [0, 1, 2, ...]
    
    # Plot the probabilities for each class with class labels on the x-axis
    plt.bar(class_labels, probs, color='blue', alpha=0.7)
    plt.title(f'Class Probabilities (Predicted: {predicted_class})')
    plt.xlabel('Class')
    plt.ylabel('Probability')
    plt.show()
    return predicted_class
    
    
def main(testtttt):
    
    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available()

    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device detected :",device)
    device = torch.device("cpu")  
    
        
    #"""
    train_kwargs = {'batch_size': 64}
    test_kwargs = {'batch_size': 1000}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)
    # Les deux tuples de valeurs (0.1307,) et (0.3081,) correspondent respectivement à la moyenne et à l'écart type calculés à partir des données d'entraînement du jeu de données MNIST
    
    transform=transforms.Compose([
        transforms.ToTensor()
        ])
    
    
    
    dataset1 = datasets.MNIST('../data', train=True, download=True,
                       transform=transform)
    dataset2 = datasets.MNIST('../data', train=False,
                       transform=transform)
    
    
    train_loader = torch.utils.data.DataLoader(dataset1,**train_kwargs)
    test_loader = torch.utils.data.DataLoader(dataset2,**test_kwargs)
    print(train_kwargs)
    
    
    # utilisation du bon composant 
    model = Net().to(device)
    
    # Adadelta ou SGD
    # lr %: Le taux d'apprentissage contrôle l'ampleur des ajustements effectués sur les poids du réseau à chaque itération d'entraînement
    # momentum % : le momentum permet au modèle de conserver une "mémoire" de la direction des itérations précédentes
        # 0 signifie pas de momentum et 1 signifie un momentum complet
    model.optimizer = optim.Adadelta(model.parameters(), lr=0.8)
    #optimizer = optim.SGD(model.parameters(), lr=1.0, momentum=0.5)
    # ordonnanceur : ajuste dynamiquement le taux d'apprentissage au cours de l'entraînement
        # StepLR ajuste le taux d'apprentissage à des moments spécifiques pendant l'entraînement.
    scheduler = StepLR(model.optimizer, step_size=1, gamma=0.7)
    
    """
    for epoch in range(1, nb_epoche + 1):
        train(model, device, train_loader, model.optimizer, epoch)
        LOSS = test(model, device, test_loader)
        scheduler.step()
    end = timer()
    
    model.sauvegardeReseau(save_path)
    
    
    

    print(end - start,"sec") # Time in seconds
    """
    #"""
    
    
    
    # test
    model = Net().to(device)
    model.importerReseau(save_path)
    
    # test une image
    model.eval()
    
    image_path = testtttt  # Replace with the path to your 28x28 PNG image
    
    image = Image.open(image_path).convert('L')  # Convert to grayscale
    
    image = PIL.ImageOps.invert(image)
    
    image = image.resize((28,28))
    
    image.show()
    # Apply the same transformations as during training
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    
    # Apply transformations to the image
    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
    
    # If available, move the input tensor to GPU
    device = torch.device("cpu")
    input_tensor = input_tensor.to(device)
    
    # Make predictions
    with torch.no_grad():
        output = model(input_tensor)
    
    # Get the predicted class
    predicted_class = torch.argmax(output).item()

    print("Predicted Class:", predicted_class)
    
   
    # Convert the output tensor to probabilities using softmax
    probs = F.softmax(output, dim=1)[0].cpu().numpy()
    
    # Convert the output tensor to probabilities using softmax
    probs = F.softmax(output, dim=1)[0].cpu().numpy()
    
    # Get the class labels (replace with your actual class labels)
    class_labels = [str(i) for i in range(len(probs))]  # Example: [0, 1, 2, ...]
    
    # Plot the probabilities for each class with class labels on the x-axis
    plt.bar(class_labels, probs, color='blue', alpha=0.7)
    plt.title(f'Class Probabilities (Predicted: {predicted_class})')
    plt.xlabel('Class')
    plt.ylabel('Probability')
    plt.show()
    return predicted_class


if __name__ == "__main__":
        main()
        
        
        
""" 
   if (not(os.path.exists(save_path))):
else :
        print("test")
        
        # import info model
        
        model = Net().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']
        loss = checkpoint['loss']
        
        # test une image
        model.eval()
        
        
        
        image_path = 'test.jpg'  # Replace with the path to your 28x28 PNG image
        
        image = Image.open(image_path).convert('L')  # Convert to grayscale
        
        #image = PIL.ImageOps.invert(image)
        
        image.show()
        # Apply the same transformations as during training
        transform = transforms.Compose([
            transforms.ToTensor()
        ])
        
        # Apply transformations to the image
        input_tensor = transform(image)
        input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
        
        # If available, move the input tensor to GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_tensor = input_tensor.to(device)
        
        # Make predictions
        with torch.no_grad():
            output = model(input_tensor)
        
        # Get the predicted class
        predicted_class = torch.argmax(output).item()

        print("Predicted Class:", predicted_class)
        
       
        # Convert the output tensor to probabilities using softmax
        probs = F.softmax(output, dim=1)[0].cpu().numpy()
        
        # Convert the output tensor to probabilities using softmax
        probs = F.softmax(output, dim=1)[0].cpu().numpy()
        
        # Get the class labels (replace with your actual class labels)
        class_labels = [str(i) for i in range(len(probs))]  # Example: [0, 1, 2, ...]
        
        # Plot the probabilities for each class with class labels on the x-axis
        plt.bar(class_labels, probs, color='blue', alpha=0.7)
        plt.title(f'Class Probabilities (Predicted: {predicted_class})')
        plt.xlabel('Class')
        plt.ylabel('Probability')
        plt.show()
        
        
        




# Load the PNG image
transform=transforms.Compose([
    transforms.ToTensor()
    ])
mnist_dataset = datasets.MNIST('../data', train=True, download=True,
                   transform=transform)
index = 0
image, label = mnist_dataset[index]

# Convert the PyTorch tensor to a PIL Image
image_pil = transforms.ToPILImage()(image)

# Display the image
image_pil.show()
"""
    
    
