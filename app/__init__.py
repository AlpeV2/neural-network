from flask import Flask, request, render_template
import os
from .models.pytorch_model import main
from .routes import configure_routes


def create_app():
    app = Flask(__name__, static_url_path="/static")

    UPLOAD_FOLDER = './app/static/imageUpload/'
    app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

    configure_routes(app)

    return app
