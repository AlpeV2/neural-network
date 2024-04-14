# Projet d'Intelligence Artificielle : Reconnaissance de Pokémon

## nom du groupe : groupe 

### Présentation du projet : 

Ce projet consiste en la création et l'entraînement d'un réseau de neurones pour la reconnaissance de Pokémon. Nous avons développé un modèle d'intelligence artificielle capable d'identifier différents Pokémon à partir de dessins. Pour permettre aux utilisateurs de tester les capacités de notre réseau, nous avons également créé un site web interactif. 

#### Membres de l'Équipe:
- ATTIA Corentin
- ERGHAI Abdelmounaim
- KARANFIL Alpay
- STEPHANOU Dimitrios

#### Encadrant:
- Alexandre MEYER


#### Lancement du projet:

1. Se placer à la racine du projet
2. Lancement du serveur avec la commande: "python run.py"
3. Ouvrir dans un navigateur web l'adresse suivant:"http://127.0.0.1:5000"

#### Utilisation du site web: 

Le site web est composé: 
1. D'un canvas pour dessiner les pokemons qui seront identifié par l'IA.
2. D'une galerie d'image des pokemons qui peuvent être reconnu.
3. Un bloc où seront affiché ces images pour être ensuite dessiné par l'utilisateur.
4. Et puis un formulaire de soumission du dessin.   


#### Hierarchie du dossier:

 Dans le dossier "app" on retrouve:
- "models": Les fichier python qui créer notre reseau de neuronnes
- "static": Le js, le css de notre site web et  la base de données des pokemons 
- "templates": Le code html du site. 