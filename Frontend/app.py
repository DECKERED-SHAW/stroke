from flask import Flask, render_template, request, redirect, url_for, flash, session
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

# Initialize Flask App
app = Flask(__name__)
app.secret_key = "your_secret_key"

# Load the trained CNN model
model = load_model("cnn_model.h5")

# Configure Uploads Folder
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Dummy User Authentication
users = {"testuser": "password123"}

# Class Labels
CLASS_LABELS = ['Hemorrhagic_Brain_Stoke','Ischemic_Brain_Stoke', 'No_Brain Stoke']


# ---------- Home Page ----------
@app.route("/")
def home():
    return render_template("home.html")


# ---------- Signup ----------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username in users:
            flash("Username already exists!", "danger")
        else:
            users[username] = password
            flash("Signup successful! Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("signup.html")


# ---------- Login ----------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username in users and users[username] == password:
            session["user"] = username
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid credentials, please try again.", "danger")

    return render_template("login.html")


# ---------- Logout ----------
@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("home"))


# ---------- Index (File Upload & Prediction) ----------
@app.route("/index", methods=["GET", "POST"])
def index():
    if "user" not in session:
        flash("Please log in first.", "warning")
        return redirect(url_for("login"))

    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            # Predict uploaded image
            class_label, confidence, probabilities = predict_image(filepath)

            return render_template("result.html", filepath=filepath, class_label=class_label, confidence=confidence, probabilities=probabilities)

    return render_template("index.html")


# ---------- Image Prediction ----------
def predict_image(img_path, target_size=(224, 224)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Model prediction
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    class_label = CLASS_LABELS[class_index]
    confidence = round(100 * np.max(prediction), 2)

    return class_label, confidence, prediction[0]


# ---------- Run Flask App ----------
if __name__ == "__main__":
    app.run(debug=True)
