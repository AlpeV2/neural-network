# app/routes.py

from flask import Flask, request, render_template
import os
from app.models.NNuser import predictionChiffre,predictionPokemonCouleur  # Importez la fonction test


def configure_routes(app):
    @app.route('/')
    def home():
        return render_template('index.html')

    @app.route('/upload', methods=['POST'])
    def upload_file():
        if 'file' not in request.files:
            return 'No file part'
        file = request.files['file']
        if file.filename == '':
            return 'No selected file'
        if file:
            print(file)
            filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filename)
            predictions = predictionChiffre(filename)
            # ou predictions = predictionPokemonCouleur(filename)
            return render_template('result.html', predictions=predictions)


