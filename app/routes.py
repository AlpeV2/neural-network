# app/routes.py

from flask import Flask, request, render_template
import os
from app.models.pytorch_model import main  # Importez la fonction main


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
            predictions = main(filename)
            return render_template('result.html', predictions=predictions)


