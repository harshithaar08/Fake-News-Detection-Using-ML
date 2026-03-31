from flask import Flask, render_template, request, redirect, session, flash, jsonify, make_response
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import os
import joblib
import re
from PIL import Image
import numpy as np
import json

# 🔵 Email imports
import smtplib
import ssl
from email.message import EmailMessage
from datetime import datetime

print("DATABASE FILE LOCATION:", os.path.abspath("users.db"))

app = Flask(__name__)
app.secret_key = os.urandom(24)

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# 🔵 Add timeout to reduce "database is locked" errors
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    "connect_args": {"timeout": 30}
}

db = SQLAlchemy(app)

# 🔵 Email configuration
YOUR_EMAIL = "groups2770@gmail.com"
APP_PASSWORD = "Mlproject@11"

# -------------------------------------------------
# USER DATABASE MODEL
# -------------------------------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    first_name = db.Column(db.String(100))
    middle_name = db.Column(db.String(100))
    last_name = db.Column(db.String(100))
    phone = db.Column(db.String(20))


# -------------------------------------------------
# FEEDBACK DATABASE MODEL
# -------------------------------------------------
class Feedback(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_email = db.Column(db.String(200))
    subject = db.Column(db.String(300))
    message = db.Column(db.Text)
    timestamp = db.Column(db.String(100))


# -------------------------------------------------
# HISTORY TABLE
# -------------------------------------------------
class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    action = db.Column(db.String(200), nullable=False)
    timestamp = db.Column(db.String(50), nullable=False)


# -------------------------------------------------
# LOAD MACHINE LEARNING MODELS
# -------------------------------------------------
try:
    text_model = joblib.load("models/text_pipeline.pkl")
    print("TEXT MODEL LOADED")
except Exception as e:
    text_model = None
    print("TEXT MODEL NOT FOUND!", e)

try:
    image_model = joblib.load("models/image_model.pkl")
    print("IMAGE MODEL LOADED")
except Exception as e:
    image_model = None
    print("IMAGE MODEL NOT FOUND!", e)


# -------------------------------------------------
# CLEAN TEXT FUNCTION
# -------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
PUNCT_RE = re.compile(r"[^\w\s]")

def clean_text(text):
    text = URL_RE.sub(" ", text)
    text = PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


# -------------------------------------------------
# ROUTES
# -------------------------------------------------
@app.route("/")
def index():
    return redirect("/login")


@app.route("/home")
def home():
    if "user_id" not in session:
        return redirect("/login")
    user = User.query.get(session["user_id"])
    return render_template("home.html", user=user)


# -------------------------------------------------
# ABOUT PAGE (Displays Theory Only)
# -------------------------------------------------
@app.route("/about")
def about():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("about.html")


# -------------------------------------------------
# ABOUT CHAT ROUTE
# -------------------------------------------------
@app.route("/about_chat", methods=["POST"])
def about_chat():
    data = request.get_json()
    user_msg = data.get("message", "").strip().lower()

    if not user_msg:
        return jsonify({"reply": "Please type something."})

    # ==========================================================
    #     PROJECT INFORMATION ANSWERS (FULL ADVANCED BLOCK)
    # ==========================================================

    # --- Project Overview ---
    if ("project" in user_msg or "what is this" in user_msg or "explain project" in user_msg):
        return jsonify({"reply":
        "PROJECT OVERVIEW:\n"
        "This is an AI-Powered Fake News & AI Image Detection System.\n"
        "It detects misinformation in text and images using ML and CNN models,\n"
        "and includes authentication, history tracking, dataset processing,\n"
        "and an offline ChatGPT-style assistant.\n"
        "\nYou can ask: project features / architecture / workflows / abstract."
        })

    # --- Technical Abstract ---
    if "abstract" in user_msg or "technical abstract" in user_msg:
        return jsonify({"reply":
        "TECHNICAL ABSTRACT:\n"
        "This system uses NLP techniques (TF-IDF + ML models) to classify text\n"
        "as verified or unverified. For images, a CNN model identifies AI-generated content.\n"
        "Flask manages backend logic, SQLite stores user data, and an offline chatbot\n"
        "provides interactive explanations. The project acts as a complete full-stack\n"
        "misinformation detection platform."
        })

    # --- Features ---
    if "features" in user_msg or "what can this do" in user_msg:
        return jsonify({"reply":
        "FEATURES OF THE SYSTEM:\n"
        "• Text fake news detection\n"
        "• Image authenticity detection\n"
        "• Offline ChatGPT-style assistant\n"
        "• Login / Signup / Forgot password\n"
        "• Profile update + delete account\n"
        "• History logging\n"
        "• Data export\n"
        "• Terms, Privacy Policy, About, Contact pages\n"
        })

    # --- Architecture ---
    if "architecture" in user_msg or "system design" in user_msg:
        return jsonify({"reply":
        "SYSTEM ARCHITECTURE:\n"
        "User → Browser → Flask Server → ML Models → Result\n"
        "Backend handles logic, authentication, predictions.\n"
        "Frontend uses HTML/CSS/JS. ML models classify text & images.\n"
        })

    # --- ML Models Used ---
    if "models" in user_msg or "ml model" in user_msg:
        return jsonify({"reply":
        "ML MODELS USED:\n"
        "1. TEXT MODEL: TF-IDF + Logistic Regression / SVM\n"
        "2. IMAGE MODEL: CNN-based classifier\n"
        "3. OFFLINE AI Assistant: Rule-based NLP engine\n"
        })

    # --- Text detection workflow ---
    if "text detection" in user_msg or "text model" in user_msg:
        return jsonify({"reply":
        "TEXT FAKE NEWS WORKFLOW:\n"
        "1. Clean text (remove URLs, punctuation, normalize)\n"
        "2. Convert text to vectors using TF-IDF\n"
        "3. Predict using ML model\n"
        "4. Output: Verified or Unverified\n"
        })

    # --- Image detection workflow ---
    if "image detection" in user_msg or "image model" in user_msg:
        return jsonify({"reply":
        "IMAGE FAKE NEWS WORKFLOW:\n"
        "1. Resize image to 224×224\n"
        "2. Normalize pixel values\n"
        "3. CNN prediction\n"
        "4. Output: REAL or AI-GENERATED\n"
        })

    # --- Dataset Info ---
    if "dataset" in user_msg or "data used" in user_msg or "training data" in user_msg:
        return jsonify({"reply":
        "DATASETS USED:\n"
        "TEXT DATASET:\n"
        "• Real + Fake news from LIAR / Kaggle datasets\n"
        "• Preprocessed with TF-IDF\n"
        "IMAGE DATASET:\n"
        "• Real images + AI-generated images\n"
        "• Used to train CNN classifier\n"
        "Better datasets → Higher accuracy."
        })

    # --- Technical Definitions ---
    if "tfidf" in user_msg:
        return jsonify({"reply":
        "TF-IDF:\n"
        "Term Frequency – Inverse Document Frequency.\n"
        "Converts text into numerical importance values.\n"
        })

    if "cnn" in user_msg:
        return jsonify({"reply":
        "CNN (Convolutional Neural Network):\n"
        "Deep learning model specialized for images.\n"
        "Extracts edges, shapes, textures for classification.\n"
        })

    if "nlp" in user_msg:
        return jsonify({"reply":
        "NLP (Natural Language Processing):\n"
        "AI field that helps computers understand human language.\n"
        })

    if "fake news" in user_msg or "define fake" in user_msg:
        return jsonify({"reply":
        "FAKE NEWS:\n"
        "Misleading or false information presented as real.\n"
        "ML helps detect suspicious patterns and verify content.\n"
        })

    # --- Advantages ---
    if "advantages" in user_msg or "benefits" in user_msg or "technical advantages" in user_msg:
        return jsonify({"reply":
        "ADVANTAGES:\n"
        "• Offline functionality\n"
        "• Handles text + images\n"
        "• Lightweight ML models\n"
        "• Secure authentication\n"
        "• Easy to integrate and extend\n"
        })

    # --- Limitations ---
    if "limitations" in user_msg or "disadvantages" in user_msg:
        return jsonify({"reply":
        "LIMITATIONS:\n"
        "• Accuracy depends on dataset size\n"
        "• CNN requires large training data\n"
        "• Chatbot is rule-based, not real GPT\n"
        "• Cannot verify live news from internet\n"
        })

    # --- Scope ---
    if "scope" in user_msg or "project scope" in user_msg:
        return jsonify({"reply":
        "PROJECT SCOPE:\n"
        "• Academic ML/NLP research\n"
        "• Journalist fact-checking tools\n"
        "• Social media misinformation filtering\n"
        "• Government information analysis\n"
        })

    # --- Future Updates ---
    if "future" in user_msg or "future scope" in user_msg:
        return jsonify({"reply":
        "FUTURE ENHANCEMENTS:\n"
        "• GPT-powered reasoning engine\n"
        "• BERT/RoBERTa transformer models\n"
        "• Deepfake video detection\n"
        "• Real-time API-based fact checking\n"
        "• Chrome browser extension\n"
        "• Mobile application\n"
        })

    # --- Updating datasets ---
    if "update dataset" in user_msg or "improve dataset" in user_msg:
        return jsonify({"reply":
        "IMPROVING DATASET:\n"
        "• Add more real + fake articles\n"
        "• Include multilingual datasets\n"
        "• Gather more AI-generated images\n"
        "• Retrain models regularly\n"
        })

    # -----------------------------
    # PROJECT ABSTRACT
    # -----------------------------
    if "abstract" in user_msg:
        return jsonify({"reply":
        "The project focuses on detecting misinformation using Machine Learning and Deep Learning. "
        "Text is processed using TF-IDF and ML classification, while images are analyzed using a CNN "
        "to detect AI-generated or fake visuals. The system includes authentication, history tracking, "
        "dataset processing, and an offline assistant."
        })

    # -----------------------------
    # PROJECT OVERVIEW
    # -----------------------------
    if "project" in user_msg or "what is this project" in user_msg:
        return jsonify({"reply":
        "This system analyzes text and images to detect fake news using ML and CNN models. "
        "It includes login/signup, profile management, data export, and a smart assistant."
        })

    # -----------------------------
    # MACHINE LEARNING
    # -----------------------------
    if "ml" in user_msg or "machine learning" in user_msg:
        return jsonify({"reply":
        "Machine Learning (ML) is a part of AI where computers learn patterns from data to make predictions. "
        "It is used for fake news detection, spam filtering, recommendations, and more."
        })

    # -----------------------------
    # ARTIFICIAL INTELLIGENCE
    # -----------------------------
    if "ai" in user_msg or "artificial intelligence" in user_msg:
        return jsonify({"reply":
        "Artificial Intelligence (AI) refers to systems that mimic human thinking, learning, and decision-making. "
        "Examples include chatbots, self-driving cars, and voice assistants."
        })

    # -----------------------------
    # TEXT DETECTION
    # -----------------------------
    if "text detection" in user_msg or "text model" in user_msg:
        return jsonify({"reply":
        "Text fake news detection uses NLP and TF-IDF vectorization to classify content "
        "as verified or unverified using ML models."
        })

    # -----------------------------
    # IMAGE DETECTION
    # -----------------------------
    if "image detection" in user_msg or "image model" in user_msg:
        return jsonify({"reply":
        "The image model uses a CNN (Convolutional Neural Network) to analyze image authenticity "
        "and detect whether it is real or AI-generated."
        })

    # -----------------------------
    # GREETINGS
    # -----------------------------
    if "hello" in user_msg or "hi" in user_msg:
        return jsonify({"reply": "Hello! How can I help you today?"})

    # -----------------------------
    # DEFAULT AI-STYLE RESPONSE
    # -----------------------------
    return jsonify({"reply":
        f"I understood your message: {user_msg}\n\n"
        "Ask me about:\n"
        "• Project Abstract\n"
        "• Machine Learning\n"
        "• AI\n"
        "• Text Detection\n"
        "• Image Detection\n"
    })


# -------------------------------------------------
# CONTACT PAGE
# -------------------------------------------------
@app.route("/contact")
def contact():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("contact.html")


# -------------------------------------------------
# SEND EMAIL ROUTE
# -------------------------------------------------
@app.route("/send_email", methods=["POST"])
def send_email():
    if "user_id" not in session:
        return redirect("/login")

    user_email = request.form.get("from_email")
    subject = request.form.get("subject")
    message = request.form.get("message")

    # --------- SAVE TO DATABASE ----------
    feedback_entry = Feedback(
        user_email=user_email,
        subject=subject,
        message=message,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    try:
        db.session.add(feedback_entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print("Feedback save error:", e)

    # --------- SEND EMAIL TO YOUR GMAIL ----------
    email = EmailMessage()
    email["From"] = user_email
    email["To"] = YOUR_EMAIL
    email["Subject"] = subject
    email.set_content(f"""
📩 New Feedback Received

From: {user_email}
Subject: {subject}

Message:
{message}
""")

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as smtp:
            smtp.login(YOUR_EMAIL, APP_PASSWORD)
            smtp.send_message(email)
        flash("Your feedback has been sent and stored successfully!", "success")

    except Exception as e:
        flash(f"Email sent failed but stored: {str(e)}", "error")

    return redirect("/contact")


@app.route("/detector")
def detector():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("predict.html")


# -------------------------------------------------
# TEXT / IMAGE DETECTOR PAGES
# -------------------------------------------------
@app.route("/text_detector_page")
def text_detector_page():
    if "user_id" not in session:
        return redirect("/login")

    new_log = History(
        user_id=session["user_id"],
        action="Opened Text Detector Page",
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    try:
        db.session.add(new_log)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print("History save error (text page):", e)

    return render_template("text_detector.html")


@app.route("/image_detector_page")
def image_detector_page():
    if "user_id" not in session:
        return redirect("/login")

    new_log = History(
        user_id=session["user_id"],
        action="Opened Image Detector Page",
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    try:
        db.session.add(new_log)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print("History save error (image page):", e)

    return render_template("image_detector.html")


# -------------------------------------------------
# SIGNUP
# -------------------------------------------------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username").strip()
        password = request.form.get("password").strip()

        if User.query.filter_by(username=username).first():
            flash("Email already exists")
            return redirect("/signup")

        hashed_pw = generate_password_hash(password)
        user = User(username=username, password=hashed_pw)

        try:
            db.session.add(user)
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            flash("Error creating account")
            print("Signup error:", e)
            return redirect("/signup")

        flash("Account created!")
        return redirect("/login")

    return render_template("signup.html")


# -------------------------------------------------
# LOGIN
# -------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username").strip()
        password = request.form.get("password").strip()

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session["user_id"] = user.id
            return redirect("/home")

        flash("Invalid login details")
    return render_template("login.html")


# -------------------------------------------------
# LOGOUT
# -------------------------------------------------
@app.route("/logout")
def logout():
    session.pop("user_id", None)
    flash("Logged out")
    return redirect("/login")


# -------------------------------------------------
# FORGOT PASSWORD
# -------------------------------------------------
@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("username").strip()
        user = User.query.filter_by(username=email).first()

        if not user:
            flash("Email not found")
            return redirect("/forgot_password")

        flash("Reset link sent (Demo Only)")
        return redirect("/login")

    return render_template("forgot_password.html")


# -------------------------------------------------
# SETTINGS / PROFILE
# -------------------------------------------------
@app.route("/settings", methods=["GET", "POST"])
def settings():
    if "user_id" not in session:
        return redirect("/login")

    user = User.query.get(session["user_id"])

    if request.method == "POST":
        user.first_name = request.form.get("first_name")
        user.middle_name = request.form.get("middle_name")
        user.last_name = request.form.get("last_name")
        user.phone = request.form.get("phone")

        new_email = request.form.get("email")
        if new_email:
            user.username = new_email

        try:
            db.session.commit()
            flash("Profile updated!")
        except Exception as e:
            db.session.rollback()
            flash("Error updating profile")
            print("Settings update error:", e)

        return redirect("/settings")

    return render_template("settings.html", user=user)


# -------------------------------------------------
# PROJECT INFO & POLICIES
# -------------------------------------------------
@app.route("/project_info")
def project_info():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("project_info.html")


@app.route("/policies")
def policies():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("policies.html")


@app.route("/terms")
def terms():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("terms_conditions.html")


@app.route("/privacy")
def privacy():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("privacy_policy.html")


@app.route("/open_source")
def open_source():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("open_source.html")


# -------------------------------------------------
# HISTORY + EXPORT + DELETE ACCOUNT
# -------------------------------------------------
@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect("/login")

    logs = History.query.filter_by(user_id=session["user_id"]).all()
    return render_template("history.html", logs=logs)


@app.route("/download_data")
def download_data():
    if "user_id" not in session:
        return redirect("/login")

    user = User.query.get(session["user_id"])
    data = {
        "email": user.username,
        "first_name": user.first_name,
        "middle_name": user.middle_name,
        "last_name": user.last_name,
        "phone": user.phone,
    }

    response = make_response(json.dumps(data, indent=4))
    response.headers["Content-Disposition"] = "attachment; filename=user_data.json"
    response.headers["Content-Type"] = "application/json"
    return response


@app.route("/delete_account", methods=["POST"])
def delete_account():
    if "user_id" not in session:
        return redirect("/login")

    user = User.query.get(session["user_id"])
    try:
        db.session.delete(user)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        flash("Error deleting account")
        print("Delete account error:", e)
        return redirect("/settings")

    session.pop("user_id", None)
    flash("Account deleted")
    return redirect("/signup")


# -------------------------------------------------
# TEXT DETECTION (FIXED)
# -------------------------------------------------
@app.route('/predict_text', methods=['POST'])
def predict_text():
    if "user_id" not in session:
        return jsonify({"error": "Not logged in"})

    text = request.form.get("text_input", "")

    if not text.strip():
        return jsonify({"error": "No text received"})

    if text_model is None:
        return jsonify({"error": "Text model not loaded on server"})

    try:
        clean = clean_text(text)
        prediction = text_model.predict([clean])[0]

        if prediction == 1:
            result = "TEXT: NEWS IS VERIFIED"
        else:
            result = "TEXT: NEWS IS UNVERIFIED"

        # ✨ SHORTEN LONG INPUT FOR CLEAN HISTORY
        short_text = text[:100] + "..." if len(text) > 100 else text

        # ✨ SAVE INPUT + OUTPUT IN HISTORY
        new_log = History(
            user_id=session["user_id"],
            action=f"TEXT INPUT: {short_text} | RESULT: {result}",
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        try:
            db.session.add(new_log)
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            print("History save error (text predict):", e)

        return jsonify({"result": result})

    except Exception as e:
        return jsonify({"error": str(e)})

# -------------------------------------------------
# IMAGE FEATURE EXTRACTION FUNCTION
# -------------------------------------------------
def extract_features_from_image(file):
    """
    Extract EXACTLY the same features used during training
    """
    img = Image.open(file).convert("RGB").resize((64, 64))

    # ✅ NORMALIZE (THIS WAS MISSING)
    arr = np.array(img, dtype=np.float32) / 255.0

    # Mean RGB (3)
    mean_color = arr.mean(axis=(0, 1))

    # Std RGB (3)
    std_color = arr.std(axis=(0, 1))

    # Grayscale
    gray = arr.mean(axis=2)

    # Edge strength (1)
    edge_strength = (
        np.abs(np.diff(gray, axis=0)).mean() +
        np.abs(np.diff(gray, axis=1)).mean()
    )

    # Color difference (1)
    color_diff = (
        np.abs(np.diff(arr, axis=0)).mean() +
        np.abs(np.diff(arr, axis=1)).mean()
    )

    features = np.concatenate([
        mean_color,
        std_color,
        [edge_strength, color_diff]
    ])

    return features.reshape(1, -1)   # shape (1, 8)


# -------------------------------------------------
# IMAGE DETECTION (FIXED FOR 8-FEATURE ML MODEL)
# -------------------------------------------------
@app.route('/predict_image', methods=['POST'])
def predict_image():
    if "user_id" not in session:
        return jsonify({"error": "Not logged in"})

    if image_model is None:
        return jsonify({"error": "Image model not loaded on server"})

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"})

    try:
        # ✅ Extract features (normalized)
        features = extract_features_from_image(file)

        # ✅ Probability-based prediction
        if hasattr(image_model, "predict_proba"):
            probs = image_model.predict_proba(features)[0]
            classes = image_model.classes_

            prob_dict = dict(zip(classes, probs))
            ai_prob = prob_dict.get(1, 0)

            if ai_prob > 0.95:
                result = "IMAGE: SUSPICIOUS IMAGE (ML BASED)"
            else:
                result = "IMAGE: IMAGE IS AUTHENTIC"

        else:
            prediction = image_model.predict(features)[0]
            result = (
                "IMAGE: SUSPICIOUS IMAGE (ML BASED)"
                if prediction == 1
                else "IMAGE: IMAGE IS AUTHENTIC"
            )

        # ✅ Save history
        new_log = History(
            user_id=session["user_id"],
            action=f"IMAGE CHECKED: {file.filename} | RESULT: {result}",
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        db.session.add(new_log)
        db.session.commit()

        return jsonify({"result": result})

    except Exception as e:
        db.session.rollback()
        print("IMAGE ERROR:", e)
        return jsonify({"error": str(e)})

# -------------------------------------------------
# RUN APP
# -------------------------------------------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
