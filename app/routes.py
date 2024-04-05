# app/routes.py

from flask import Flask, request, render_template
import os
import random
from app.models.NNuser import predictionChiffre,predictionPokemonCouleur,predictionPokemonSansCouleur  # Importez la fonction test
from PIL import Image
from io import BytesIO
import base64

def configure_routes(app):
    @app.route('/')
    def home():
        rep="./app/static/PokemonData"
        listeChemin=[]
        pokemon_label = ['Abra', 'Aerodactyl', 'Alakazam', 'Alolan Sandslash', 'Arbok', 'Arcanine', 'Articuno', 'Beedrill', 'Bellsprout', 'Blastoise', 'Bulbasaur', 'Butterfree', 'Caterpie', 'Chansey', 'Charizard', 'Charmander', 'Charmeleon', 'Clefable', 'Clefairy', 'Cloyster', 'Cubone', 'Dewgong', 'Diglett', 'Ditto', 'Dodrio', 'Doduo', 'Dragonair', 'Dragonite', 'Dratini', 'Drowzee', 'Dugtrio', 'Eevee', 'Ekans', 'Electabuzz', 'Electrode', 'Exeggcute', 'Exeggutor', 'Farfetchd', 'Fearow', 'Flareon', 'Gastly', 'Gengar', 'Geodude', 'Gloom', 'Golbat', 'Goldeen', 'Golduck', 'Golem', 'Graveler', 'Grimer', 'Growlithe', 'Gyarados', 'Haunter', 'Hitmonchan', 'Hitmonlee', 'Horsea', 'Hypno', 'Ivysaur', 'Jigglypuff', 'Jolteon', 'Jynx', 'Kabuto', 'Kabutops', 'Kadabra', 'Kakuna', 'Kangaskhan', 'Kingler', 'Koffing', 'Krabby', 'Lapras', 'Lickitung', 'Machamp', 'Machoke', 'Machop', 'Magikarp', 'Magmar', 'Magnemite', 'Magneton', 'Mankey', 'Marowak', 'Meowth', 'Metapod', 'Mew', 'Mewtwo', 'Moltres', 'MrMime', 'Muk', 'Nidoking', 'Nidoqueen', 'Nidorina', 'Nidorino', 'Ninetales', 'Oddish', 'Omanyte', 'Omastar', 'Onix', 'Paras', 'Parasect', 'Persian', 'Pidgeot', 'Pidgeotto', 'Pidgey', 'Pikachu', 'Pinsir', 'Poliwag', 'Poliwhirl', 'Poliwrath', 'Ponyta', 'Porygon', 'Primeape', 'Psyduck', 'Raichu', 'Rapidash', 'Raticate', 'Rattata', 'Rhydon', 'Rhyhorn', 'Sandshrew', 'Sandslash', 'Scyther', 'Seadra', 'Seaking', 'Seel', 'Shellder', 'Slowbro', 'Slowpoke', 'Snorlax', 'Spearow', 'Squirtle', 'Starmie', 'Staryu', 'Tangela', 'Tauros', 'Tentacool', 'Tentacruel', 'Vaporeon', 'Venomoth', 'Venonat', 'Venusaur', 'Victreebel', 'Vileplume', 'Voltorb', 'Vulpix', 'Wartortle', 'Weedle', 'Weepinbell', 'Weezing', 'Wigglytuff', 'Zapdos', 'Zubat']
        for i in pokemon_label:
            image_paths = [os.path.join('static/PokemonData/'+i, filename) for filename in os.listdir(rep+'/'+i)] 
            random_image=random.sample(image_paths,1)
            listeChemin.append((i,random_image[0]))
        return render_template('index.html',listeChemin=listeChemin)

    @app.route('/upload', methods=['POST'])
    def upload_file():
        if 'file' not in request.files:
            return 'No file part'
        file = request.files['file']
        if file.filename == '':
            image_data = request.form['image_data']
            image_data = image_data.split(",")[1]
            image_binary = BytesIO(base64.b64decode(image_data))
            image = Image.open(image_binary)
            filename = os.path.join(app.config['UPLOAD_FOLDER'], "canvas.png")
            image.save(filename)
            #predictions = predictionChiffre(filename)
            predictions = predictionPokemonCouleur(filename)
            rep="./app/static/PokemonData/"
            image_paths = [os.path.join('static/PokemonData/'+predictions, filename) for filename in os.listdir(rep+'/'+predictions)] 
            random_image=random.sample(image_paths,1)
            image_preview = random_image[0]
            print(image_preview,filename)
            return render_template('result.html', predictions=predictions,image=image_preview,filename="static/imageUpload/canvas.png")
        if file:
            print(file)
            filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            canvas = os.path.join(app.config['UPLOAD_FOLDER'], "canvas.png")
            file.save(filename)
            file.save(canvas)
            #predictions = predictionChiffre(filename)
            #predictions = predictionPokemonCouleur(filename)
            predictions = predictionPokemonSansCouleur(filename)
            rep="./app/static/PokemonData/"
            image_paths = [os.path.join('static/PokemonData/'+predictions, filename) for filename in os.listdir(rep+'/'+predictions)] 
            random_image=random.sample(image_paths,1)
            image_preview = random_image[0]
            print(image_preview,filename)
            return render_template('result.html', predictions=predictions,image=image_preview,filename="static/imageUpload/"+file.filename)


