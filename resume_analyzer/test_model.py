# test_model.py

import pandas as pd
import re
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ---------------------------------
# Load Resume Dataset
# ---------------------------------
resume_df = pd.read_csv("dataset/resume_dataset.csv")

# ---------------------------------
# Load Skills Dataset
# ---------------------------------
skills_df = pd.read_csv("dataset/skills.csv")

# ---------------------------------
# Create Master Skill List
# ---------------------------------
all_skills = []

for skills in skills_df["Skills"]:

    skill_list = skills.split(",")

    for skill in skill_list:
        all_skills.append(skill.strip().lower())

# Remove duplicates
all_skills = list(set(all_skills))

# -----------------------------
# Text Preprocessing
# -----------------------------
def preprocess_text(text):

    text = str(text).lower()

    # Keep alphanumeric, spaces, +, #, -, .
    text = re.sub(r'[^a-zA-Z0-9\s+#\-.]', ' ', text)

    # Tokenization
    words = word_tokenize(text)

    # Stopword removal
    stop_words = set(stopwords.words('english'))

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)

# -----------------------------
# Skill Extraction
# -----------------------------
def extract_skills(text):

    found_skills = []

    for skill in all_skills:
        escaped = re.escape(skill)
        
        # Avoid 'c' matching 'c++' or 'c#' if they are the only ones present
        if skill == 'c':
            pattern = r'\bc\b(?![+#])'
        else:
            # Determine trailing boundary
            if skill[-1].isalnum():
                pattern = rf'\b{escaped}\b'
            else:
                pattern = rf'\b{escaped}(?:\b|\s|$|[.,;])'
            
            # Determine leading boundary
            if skill[0].isalnum():
                pattern = rf'\b{pattern}'
            else:
                pattern = rf'(?:\b|\s|^){pattern}'
            
        if re.search(pattern, text):
            found_skills.append(skill)

    return list(set(found_skills))

# ---------------------------------
# Accuracy Evaluation
# ---------------------------------

total_resumes = 0
successful_extractions = 0

print("\n========== TESTING STARTED ==========\n")

# Take first 20 resumes for testing
sample_resumes = resume_df.head(20)

for index, row in sample_resumes.iterrows():

    resume_text = row["Resume_str"]

    # Preprocess
    processed_text = preprocess_text(resume_text)

    # Extract skills
    extracted_skills = extract_skills(processed_text)

    # Count testing
    total_resumes += 1

    # If at least 2 skills found → success
    if len(extracted_skills) >= 2:
        successful_extractions += 1

    # Print results
    print(f"\nResume {total_resumes}")

    print("Extracted Skills:")
    print(extracted_skills)

    print("--------------------------------")

# ---------------------------------
# Skill Extraction Accuracy
# ---------------------------------

accuracy = (
    successful_extractions / total_resumes
) * 100

print("\n========== FINAL RESULT ==========\n")

print(f"Total Resumes Tested: {total_resumes}")

print(f"Successful Skill Extractions: {successful_extractions}")

print(f"Skill Extraction Accuracy: {round(accuracy, 2)}%")

# ---------------------------------
# Matching Performance Testing
# ---------------------------------

print("\n========== MATCHING TEST ==========\n")

job_description = """
Looking for Data Analyst.
Skills required:
Python, SQL, Power BI, Excel, Tableau
"""

processed_jd = preprocess_text(job_description)

# Test first 5 resumes
test_resumes = resume_df.head(5)

for index, row in test_resumes.iterrows():

    resume_text = preprocess_text(row["Resume_str"])

    # TF-IDF
    documents = [resume_text, processed_jd]

    tfidf = TfidfVectorizer()

    tfidf_matrix = tfidf.fit_transform(documents)

    # Cosine Similarity
    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )

    score = round(similarity[0][0] * 100, 2)

    print(f"Resume {index + 1} Match Score: {score}%")

print("\n========== TESTING COMPLETED ==========\n")