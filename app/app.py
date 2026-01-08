from flask import Flask, Blueprint, jsonify

app = Flask(__name__)

# Create a blueprint for health
health_bp = Blueprint("health", __name__)

@health_bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

# Register the blueprint
app.register_blueprint(health_bp)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
