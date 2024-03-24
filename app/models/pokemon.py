from torchvision import datasets, transforms
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.autograd import Variable
import torch.nn.functional as F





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

nb_epoche = 30
log_interval = 10
save_path = 'app/models/saves/retrainmodel.pth'
data_dir = 'app/data/PokemonData'  # Replace this with the path to your data directory
# Get a list of class names (folder names in the data directory)
class_names = [class_name for class_name in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, class_name))]
torch.save(str(class_names),"a.txt")


# def du reseau
class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(2304, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 2304)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
        
    
    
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
   
    
def main():
    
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
    test_kwargs = {'batch_size': 64}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True,
                       'drop_last':True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)
    # Les deux tuples de valeurs (0.1307,) et (0.3081,) correspondent respectivement à la moyenne et à l'écart type calculés à partir des données d'entraînement du jeu de données MNIST
    
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    

    data_dir = "PokemonData"

    train_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    test_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset,**train_kwargs)
    test_loader = torch.utils.data.DataLoader(test_dataset,**test_kwargs)
    print(train_kwargs)

    print(test_kwargs)
    
    
    # utilisation du bon composant 
    model = CustomCNN(150).to(device)
    model.load_state_dict(torch.load('model.pth'))
    
    # Adadelta ou SGD
    # lr %: Le taux d'apprentissage contrôle l'ampleur des ajustements effectués sur les poids du réseau à chaque itération d'entraînement
    # momentum % : le momentum permet au modèle de conserver une "mémoire" de la direction des itérations précédentes
        # 0 signifie pas de momentum et 1 signifie un momentum complet
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    #model.optimizer = optim.Adadelta(model.parameters(), lr=0.8)
    #optimizer = optim.SGD(model.parameters(), lr=1.0, momentum=0.5)
    # ordonnanceur : ajuste dynamiquement le taux d'apprentissage au cours de l'entraînement
        # StepLR ajuste le taux d'apprentissage à des moments spécifiques pendant l'entraînement.
    scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    
    
    for epoch in range(nb_epoche):
        model.train()  # Mettre le modèle en mode d'entraînement

        for inputs, targets in train_loader:  # Supposons que vous avez un DataLoader pour vos données d'entraînement
            inputs, targets = inputs.to(device), targets.to(device)

            # Propagation avant
            outputs = model(inputs)

            # Calcul de la perte
            loss = criterion(outputs, targets)

            # Rétropropagation et mise à jour des poids
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f'Époque {epoch + 1}/{nb_epoche}, Perte : {loss.item()}')
    end = timer()
    
    torch.save(model.state_dict(), save_path)
    
    
    

    print(end - start,"sec") # Time in seconds
    
    #"""
    
    
    
def test (filename) :
    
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
    # test
    #model = CustomCNN(150).to(device)
    
    
    # Create an instance of your model
    model = CustomCNN(150)

    # Load the state_dict into the model
    model.load_state_dict(torch.load(save_path))

    # Set the model in evaluation mode
    model.eval()
    
    
    
    image_path = filename  # Replace with the path to your 28x28 PNG image
    
    image = Image.open(image_path)


    
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    #image.show()
    # Apply the same transformations as during training
    
    
    # Apply transformations to the image
    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
    
    # If available, move the input tensor to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_tensor = input_tensor
    
    # Make predictions
    with torch.no_grad():
        output = model(input_tensor)
    
    # Get the predicted class
    predicted_class = torch.argmax(output).item()

    print("Predicted Class :", predicted_class)
    print("Predicted Class Name :",class_names[predicted_class])
    
   
    # Convert the output tensor to probabilities using softmax
    probs = F.softmax(output, dim=1)[0].cpu().numpy()
    
    # Convert the output tensor to probabilities using softmax
    probs = F.softmax(output, dim=1)[0].cpu().numpy()
    
    # Get the class labels (replace with your actual class labels)
    class_labels = [str(class_names[i]) for i in range(len(probs))]  # Example: [0, 1, 2, ...]
    
    # Plot the probabilities for each class with class labels on the x-axis
    """plt.bar(class_labels, probs, color='blue', alpha=0.7)
    plt.title(f'Class Probabilities (Predicted: {predicted_class,class_names[predicted_class]})')
    plt.xlabel('Class')
    plt.ylabel('Probability')
    plt.show()
    """
    return class_names[predicted_class]

if __name__ == "__main__":
        test()

    
