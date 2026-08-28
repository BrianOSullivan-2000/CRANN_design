"""
Interactive Station Network Design tool.

Run with:
    STATION_DESIGN_DATA_DIR=/path/to/results/staging_area python app.py

Or in production behind Caddy, with Waitress/Gunicorn (single worker — see README):
    waitress-serve --host 127.0.0.1 --port 5085 app:app
"""
import os

from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix

from station_design import station_design_bp
from station_design.data_loader import load_network_data

DEFAULT_DATA_DIR = "./results/staging_area"


def create_app():
    app = Flask(__name__, static_folder=None)
    app.config["SECRET_KEY"] = os.environ.get("STATION_DESIGN_SECRET_KEY", "dev-key-change-me")

    # Enable ProxyFix to honor X-Forwarded-Prefix, X-Forwarded-For, and X-Forwarded-Proto from Caddy
    app.wsgi_app = ProxyFix(
        app.wsgi_app,
        x_for=1,
        x_proto=1,
        x_host=1,
        x_prefix=1,
    )

    data_dir = os.environ.get("STATION_DESIGN_DATA_DIR", DEFAULT_DATA_DIR)

    # Loaded once at startup — this is the expensive-to-produce, cheap-to-serve staged data
    # from the offline pipeline (Compute_Importance.py -> Rank_Stations.py's staging_area).
    app.config["NETWORK_DATA"] = load_network_data(data_dir)

    app.register_blueprint(station_design_bp)
    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5085)