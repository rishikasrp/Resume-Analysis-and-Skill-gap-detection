import pandas as pd
import re
import joblib
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Load dataset
resume_df = pd.read_csv("dataset/resume_dataset.csv")

# Preprocessing function preserving special characters
def preprocess_text(text):
    text = str(text).lower()
    # Keep alphanumeric, spaces, +, #, -, .
    text = re.sub(r'[^a-zA-Z0-9\s+#\-.]', ' ', text)
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

print("Preprocessing dataset...")
resume_df["Processed_Resume"] = resume_df["Resume_str"].apply(preprocess_text)

# Features and labels
X = resume_df["Processed_Resume"]
y = resume_df["Category"]

# Train Test Split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True,
    max_features=30000,
    stop_words='english'
)

X_train = vectorizer.fit_transform(X_train_raw)
X_test = vectorizer.transform(X_test_raw)

# Model
print("Training RandomForest Classifier...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = round(
    accuracy_score(y_test, predictions) * 100,
    2
)

print("Model Accuracy:", accuracy, "%")
# Save model
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(
    accuracy,
    "model_accuracy.pkl"
)

print("Model Saved Successfully")