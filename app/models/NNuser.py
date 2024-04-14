try:
    from modelNN import Chiffre28x28Classification,PokemonCouleurClassification,save_path_mnist,save_path_pokemon_color,pokemon_label,PokemonSansCouleurClassification,save_path_pokemon_without_color
except:
    from app.models.modelNN import Chiffre28x28Classification,PokemonCouleurClassification,save_path_mnist,save_path_pokemon_color,pokemon_label,PokemonSansCouleurClassification,save_path_pokemon_without_color
import torch 
from PIL import Image  
from torchvision import transforms



def predictionChiffre(image_path):
    
    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available()
    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device detected :",device) 


    model = Chiffre28x28Classification().to(device)
    save = torch.load(save_path_mnist)
    model.load_state_dict(save)
    model.eval()


    image = Image.open(image_path)
    
    image.show()
    # Apply the same transformations as during training
    transform = transforms.Compose([
        transforms.Grayscale(),  # Convertir en image en niveaux de gris
        transforms.functional.invert,  # Inverser les couleurs de l'image
        transforms.Resize((28, 28)),  # Redimensionner l'image à la taille souhaitée
        transforms.ToTensor()  # Convertir l'image en tenseur PyTorch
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
    return predicted_class






def predictionPokemonCouleur(image_path):
    
    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available()
    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device detected :",device) 

    model = PokemonCouleurClassification(len(pokemon_label)).to(device)
    save = torch.load(save_path_pokemon_color)
    model.load_state_dict(save)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    
    # Apply the same transformations as during training
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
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
    image.close()
    return pokemon_label[predicted_class]


def predictionPokemonSansCouleur(image_path):
    
    use_cuda = torch.cuda.is_available()
    use_mps = torch.backends.mps.is_available()
    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device detected :",device) 

    model = PokemonSansCouleurClassification(len(pokemon_label)).to(device)
    save = torch.load(save_path_pokemon_without_color)
    model.load_state_dict(save)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    
    # Apply the same transformations as during training
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize((0.5),(0.5))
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
    image.close()
    return pokemon_label[predicted_class]


def main():
    print("start")
    pred = predictionPokemonCouleur("bellsprout.jpg")
    print("Predicted Class:", pred)




if __name__ == "__main__":
    main()