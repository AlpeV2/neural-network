import torch.nn as nn
import torch.nn.functional as F
import torch

pokemon_label = ['Abra', 'Aerodactyl', 'Alakazam', 'Alolan Sandslash', 'Arbok', 'Arcanine', 'Articuno', 'Beedrill', 'Bellsprout', 'Blastoise', 'Bulbasaur', 'Butterfree', 'Caterpie', 'Chansey', 'Charizard', 'Charmander', 'Charmeleon', 'Clefable', 'Clefairy', 'Cloyster', 'Cubone', 'Dewgong', 'Diglett', 'Ditto', 'Dodrio', 'Doduo', 'Dragonair', 'Dragonite', 'Dratini', 'Drowzee', 'Dugtrio', 'Eevee', 'Ekans', 'Electabuzz', 'Electrode', 'Exeggcute', 'Exeggutor', 'Farfetchd', 'Fearow', 'Flareon', 'Gastly', 'Gengar', 'Geodude', 'Gloom', 'Golbat', 'Goldeen', 'Golduck', 'Golem', 'Graveler', 'Grimer', 'Growlithe', 'Gyarados', 'Haunter', 'Hitmonchan', 'Hitmonlee', 'Horsea', 'Hypno', 'Ivysaur', 'Jigglypuff', 'Jolteon', 'Jynx', 'Kabuto', 'Kabutops', 'Kadabra', 'Kakuna', 'Kangaskhan', 'Kingler', 'Koffing', 'Krabby', 'Lapras', 'Lickitung', 'Machamp', 'Machoke', 'Machop', 'Magikarp', 'Magmar', 'Magnemite', 'Magneton', 'Mankey', 'Marowak', 'Meowth', 'Metapod', 'Mew', 'Mewtwo', 'Moltres', 'MrMime', 'Muk', 'Nidoking', 'Nidoqueen', 'Nidorina', 'Nidorino', 'Ninetales', 'Oddish', 'Omanyte', 'Omastar', 'Onix', 'Paras', 'Parasect', 'Persian', 'Pidgeot', 'Pidgeotto', 'Pidgey', 'Pikachu', 'Pinsir', 'Poliwag', 'Poliwhirl', 'Poliwrath', 'Ponyta', 'Porygon', 'Primeape', 'Psyduck', 'Raichu', 'Rapidash', 'Raticate', 'Rattata', 'Rhydon', 'Rhyhorn', 'Sandshrew', 'Sandslash', 'Scyther', 'Seadra', 'Seaking', 'Seel', 'Shellder', 'Slowbro', 'Slowpoke', 'Snorlax', 'Spearow', 'Squirtle', 'Starmie', 'Staryu', 'Tangela', 'Tauros', 'Tentacool', 'Tentacruel', 'Vaporeon', 'Venomoth', 'Venonat', 'Venusaur', 'Victreebel', 'Vileplume', 'Voltorb', 'Vulpix', 'Wartortle', 'Weedle', 'Weepinbell', 'Weezing', 'Wigglytuff', 'Zapdos', 'Zubat']
pokemon_label_test = ['Haunter', 'Mew', 'Rhydon', 'Diglett', 'Pinsir', 'Pidgeot', 'Rhyhorn', 'Flareon', 'Zapdos', 'Victreebel', 'Mankey', 'Arbok', 'Goldeen', 'Charizard', 'Alakazam', 'Ninetales', 'Machamp', 'Shellder', 'Seel', 'Meowth', 'Gengar', 'Dratini', 'Gyarados', 'Starmie', 'Venonat', 'Cubone', 'Lapras', 'Hitmonchan', 'Kakuna', 'Marowak', 'Eevee', 'Aerodactyl', 'Venomoth', 'Rattata', 'Kabutops', 'Nidoqueen', 'Snorlax', 'Ditto', 'Pidgey', 'Weepinbell', 'Nidorina', 'Staryu', 'Poliwrath', 'Tentacruel', 'Chansey', 'Doduo', 'Articuno', 'Zubat', 'Horsea', 'Golduck', 'Hypno', 'Porygon', 'Slowbro', 'Jynx', 'Lickitung', 'Squirtle', 'Nidorino', 'Jigglypuff', 'Gastly', 'Nidoking', 'Voltorb', 'Raichu', 'Kadabra', 'Vaporeon', 'Kangaskhan', 'Magikarp', 'Dragonair', 'Exeggcute', 'Pikachu', 'Ivysaur', 'Rapidash', 'Wartortle', 'Magneton', 'Primeape', 'Farfetchd', 'Sandslash', 'Weedle', 'Electabuzz', 'Hitmonlee', 'Koffing', 'Grimer', 'Caterpie', 'Butterfree', 'Dugtrio', 'Gloom', 'Ponyta', 'Blastoise', 'Mewtwo', 'Tauros', 'Pidgeotto', 'Seaking', 'Jolteon', 'Vulpix', 'Beedrill', 'Vileplume', 'Psyduck', 'Electrode', 'Parasect', 'MrMime', 'Tentacool', 'Bellsprout', 'Omanyte', 'Arcanine', 'Oddish', 'Ekans', 'Machop', 'Fearow', 'Metapod', 'Clefairy', 'Cloyster', 'Graveler', 'Dodrio', 'Golbat', 'Wigglytuff', 'Poliwag', 'Machoke', 'Slowpoke', 'Exeggutor', 'Spearow', 'Magmar', 'Tangela', 'Geodude', 'Drowzee', 'Abra', 'Moltres', 'Omastar', 'Charmander', 'Seadra', 'Sandshrew', 'Magnemite', 'Weezing', 'Dragonite', 'Kingler', 'Dewgong', 'Bulbasaur', 'Raticate', 'Venusaur', 'Clefable', 'Scyther', 'Poliwhirl', 'Growlithe', 'Charmeleon']
pokemon_data_path = '../static/PokemonData'  
save_path_mnist = 'app/models/saves/mnist.pth'
save_path_pokemon_color = 'app/models/saves/retrainmodel.pth'
save_path_pokemon_without_color = 'app/models/saves/pokemon_sans_couleurs.pth'

class PokemonCouleurClassification(nn.Module):
    def __init__(self, num_classes):
        super(PokemonCouleurClassification, self).__init__()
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
    
class PokemonSansCouleurClassification(nn.Module):
    def __init__(self, num_classes):
        super(PokemonSansCouleurClassification, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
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
    


class Chiffre28x28Classification(nn.Module):
    def __init__(self):
        super(Chiffre28x28Classification, self).__init__()
        self.conv1 = nn.Conv2d(1, 128, 3, 1)
        self.conv2 = nn.Conv2d(128, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 50)
        self.fc3 = nn.Linear(50, 50)
        self.fc4 = nn.Linear(50, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        x = F.relu(x)
        x = self.fc3(x)
        x = F.relu(x)
        x = self.fc4(x)
        # Application de la fonction log_softmax pour obtenir des probabilités normalisées
        output = F.log_softmax(x, dim=1)
        return output
    
