
from flask import Flask, render_template, request, redirect, url_for, flash, session
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import os

# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

# Initialize Flask App
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

app.secret_key = os.environ.get("SECRET_KEY", "your_secret_key")

# Load CNN Model from Backend folder
MODEL_PATH = os.path.join(PROJECT_DIR, "Backend", "cnn_model.h5")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"CNN model not found: {MODEL_PATH}")

model = load_model(MODEL_PATH, compile=False)

# Configure Upload Folder
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Allowed image extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Dummy User Authentication
users = {"testuser": "password123"}

# Class Labels
CLASS_LABELS = [
    "Hemorrhagic_Brain_Stoke",
    "Ischemic_Brain_Stoke",
    "No_Brain Stoke"
]


# Check allowed file extensions
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# Home Page
@app.route("/")
def home():
    return render_template("home.html")


# Signup
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please enter username and password.", "danger")

        elif username in users:
            flash("Username already exists!", "danger")

        else:
            users[username] = password
            flash("Signup successful! Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("signup.html")


# Login
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username in users and users[username] == password:
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("index"))

        flash("Invalid credentials, please try again.", "danger")

    return render_template("login.html")


# Logout
@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("home"))


# Index: File Upload and Prediction
@app.route("/index", methods=["GET", "POST"])
def index():

    if "user" not in session:
        flash("Please log in first.", "warning")
        return redirect(url_for("login"))

    if request.method == "POST":

        if "file" not in request.files:
            flash("No file selected.", "danger")
            return redirect(url_for("index"))

        file = request.files["file"]

        if file.filename == "":
            flash("Please select an image.", "danger")
            return redirect(url_for("index"))

        if not allowed_file(file.filename):
            flash("Only PNG, JPG and JPEG images are allowed.", "danger")
            return redirect(url_for("index"))

        filename = secure_filename(file.filename)

        filepath = os.path.join(UPLOAD_FOLDER, filename)

        try:
            file.save(filepath)

            class_label, confidence, probabilities = predict_image(filepath)

            return render_template(
                "result.html",
                filepath=url_for(
                    "static",
                    filename="uploads/" + filename
                ),
                class_label=class_label,
                confidence=confidence,
                probabilities=probabilities
            )

        except Exception as e:
            app.logger.exception("Image prediction failed")
            flash("Unable to process image. Please try another image.", "danger")
            return redirect(url_for("index"))

    return render_template("index.html")


# Image Prediction
def predict_image(img_path, target_size=(224, 224)):

    img = image.load_img(
        img_path,
        target_size=target_size,
        color_mode="rgb"
    )

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)

    class_index = int(np.argmax(prediction))

    if len(CLASS_LABELS) != prediction.shape[-1]:
        raise ValueError("Model output does not match the number of class labels.")

    class_label = CLASS_LABELS[class_index]

    confidence = round(float(np.max(prediction)) * 100, 2)

    probabilities = prediction[0].tolist()

    return class_label, confidence, probabilities


# Run Flask App
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
