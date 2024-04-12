from modelNN import pokemon_label,pokemon_data_path, PokemonSansCouleurClassification,pokemon_label_test
from trainNN import *
from torchvision import datasets, transforms
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from timeit import default_timer as timer
import torch.nn as nn
from PIL import Image
import numpy as np

save_path = 'saves/pokemon_sans_couleurs1.pth'
nb_epoche = 5

def pokemonSansCouleurTrain():
    
    start = 0
    print("starting train")

    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available()

    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device detected :",device)
    
    train_kwargs = {'batch_size': 64}
    test_kwargs = {'batch_size': 64}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True,
                       'drop_last':True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)
    
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((0.5), (0.5))
    ])
    

    data_dir = pokemon_data_path


    train_dataset = datasets.ImageFolder(root="../static/pokemon", transform=transform)
    test_dataset = datasets.ImageFolder(root="../static/PokemonData", transform=transform)
    
    train_loader = torch.utils.data.DataLoader(train_dataset,**train_kwargs)
    test_loader = torch.utils.data.DataLoader(test_dataset,**test_kwargs)
    print(train_kwargs)

    print(test_kwargs)
    
    
    # utilisation du bon composant 
    model = PokemonSansCouleurClassification(len(pokemon_label_test)).to(device)
    #model.load_state_dict(torch.load(save_path))
    
    # Adadelta ou SGD
    # lr %: Le taux d'apprentissage contrôle l'ampleur des ajustements effectués sur les poids du réseau à chaque itération d'entraînement
    # momentum % : le momentum permet au modèle de conserver une "mémoire" de la direction des itérations précédentes
        # 0 signifie pas de momentum et 1 signifie un momentum complet
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.1)
    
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
    model.to("cpu")
    torch.save(model.state_dict(), save_path)
    
    
    

    print(end - start,"sec") # Time in seconds


def main():
    print("début")
    pokemonSansCouleurTrain()
    print("finito")


if __name__ == "__main__":
    main()