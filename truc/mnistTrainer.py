from trainNN import *
from modelNN import Chiffre28x28Classification, PokemonCouleurClassification
from torchvision import datasets, transforms
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from timeit import default_timer as timer

nb_epoche = 1

def mnistTrain():

    start = timer()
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
    test_kwargs = {'batch_size': 1000}

    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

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
    model = Chiffre28x28Classification().to(device)
    
    # Adadelta ou SGD
    # lr %: Le taux d'apprentissage contrôle l'ampleur des ajustements effectués sur les poids du réseau à chaque itération d'entraînement
    # momentum % : le momentum permet au modèle de conserver une "mémoire" de la direction des itérations précédentes
        # 0 signifie pas de momentum et 1 signifie un momentum complet
    
    model.optimizer = optim.Adadelta(model.parameters(), lr=0.8)
    #optimizer = optim.SGD(model.parameters(), lr=1.0, momentum=0.5)
    # ordonnanceur : ajuste dynamiquement le taux d'apprentissage au cours de l'entraînement
        # StepLR ajuste le taux d'apprentissage à des moments spécifiques pendant l'entraînement.
    scheduler = StepLR(model.optimizer, step_size=1, gamma=0.7)
    
    for epoch in range(1, nb_epoche + 1):
        train(model, device, train_loader, model.optimizer, epoch)
        LOSS = test(model, device, test_loader)
        scheduler.step()
    end = timer()

    
    print("sauvegarde du modéle")
    model.to("cpu")
    torch.save({
                'model_state_dict':model.state_dict()
                    },"mnist.pth")
    
    print("time spent :",end - start,"sec") # Time in seconds

def main():
    print("début")
    mnistTrain()


if __name__ == "__main__":
    main()