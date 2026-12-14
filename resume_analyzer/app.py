# app.py – Resume Analysis & Multi-Job Recommendation System
# Refactored: Modular, clean, and fully error-handled.

import os
import re
import io
import joblib

import pdfplumber
import docx2txt
import pandas as pd
import nltk
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for server use
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, send_file, redirect, url_for, jsonify
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
# NLTK Setup
# ─────────────────────────────────────────────
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ─────────────────────────────────────────────
# Flask App Setup
# ─────────────────────────────────────────────
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
REPORTS_FOLDER = "reports"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = "resume_analyzer_secret_key_2024"

# ─────────────────────────────────────────────
# Load ML Model (at startup – once)
# ─────────────────────────────────────────────
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
model_accuracy = joblib.load("model_accuracy.pkl")

# ─────────────────────────────────────────────
# Load Skills Dataset (at startup – once)
# ─────────────────────────────────────────────
skills_df = pd.read_csv("dataset/skills.csv")

# Build a flat list of all known technical skills (lowercase)
all_skills = set()
for skills_str in skills_df["Skills"]:
    for skill in skills_str.split(","):
        all_skills.add(skill.strip().lower())

# ─────────────────────────────────────────────
# SKILL NORMALIZATION DICTIONARY
# Maps synonyms → canonical skill name.
# Add new synonyms here to extend normalization.
# ─────────────────────────────────────────────
SKILL_SYNONYMS = {
    # SQL family
    "mysql":        "sql",
    "postgresql":   "sql",
    "postgres":     "sql",
    "sql server":   "sql",
    "mssql":        "sql",
    "sqlite":       "sql",
    "mariadb":      "sql",
    "pl/sql":       "sql",
    "t-sql":        "sql",

    # JavaScript
    "js":           "javascript",
    "es6":          "javascript",
    "ecmascript":   "javascript",
    "typescript":   "typescript",   # kept separate but normalized
    "ts":           "typescript",

    # Machine Learning / AI
    "ml":           "machine learning",
    "ai":           "artificial intelligence",
    "deep learning": "deep learning",
    "dl":           "deep learning",
    "nlp":          "nlp",
    "natural language processing": "nlp",
    "computer vision": "computer vision",
    "cv":           "computer vision",

    # React / Node
    "reactjs":      "react",
    "react.js":     "react",
    "react js":     "react",
    "nodejs":       "nodejs",
    "node.js":      "nodejs",
    "node js":      "nodejs",
    "node":         "nodejs",

    # C family
    "c++":          "c++",
    "cpp":          "c++",
    "c#":           "c#",
    "csharp":       "c#",

    # Version Control
    "github":       "git",
    "gitlab":       "git",
    "bitbucket":    "git",

    # Cloud
    "amazon web services": "aws",
    "google cloud": "gcp",
    "gcp":          "gcp",
    "google cloud platform": "gcp",
    "azure":        "azure",
    "microsoft azure": "azure",

    # Python ecosystem
    "sklearn":      "scikit-learn",
    "scikit learn": "scikit-learn",

    # Frameworks
    "angular.js":   "angular",
    "angularjs":    "angular",
    "vuejs":        "vue",
    "vue.js":       "vue",
    "expressjs":    "expressjs",
    "express.js":   "expressjs",
    "express":      "expressjs",

    # Data / Viz
    "powerbi":      "power bi",
    "power-bi":     "power bi",
    "ms excel":     "excel",
    "microsoft excel": "excel",

    # DevOps / Container
    "k8s":          "kubernetes",
    "terraform":    "terraform",
    "jenkins":      "jenkins",
    "ansible":      "ansible",

    # Mobile
    "react-native": "react native",
    "flutter":      "flutter",
    "dart":         "dart",
    "kotlin":       "kotlin",
    "android":      "android studio",

    # Other
    "mongo":        "mongodb",
    "mongo db":     "mongodb",
    "postgres sql": "sql",
}

# ─────────────────────────────────────────────
# SOFT SKILLS FILTER (excluded from technical matching)
# ─────────────────────────────────────────────
SOFT_SKILLS = {
    "communication", "leadership", "teamwork", "team work",
    "time management", "adaptability", "creativity",
    "critical thinking", "problem solving", "problem-solving",
    "interpersonal", "collaboration", "initiative", "motivation",
    "presentation", "negotiation", "conflict resolution",
    "emotional intelligence", "work ethic", "attention to detail",
    "decision making", "decision-making", "multitasking",
    "analytical thinking", "self-motivation", "organizational skills",
    "public speaking", "active listening", "flexibility",
    "empathy", "patience", "integrity", "accountability",
    "professionalism", "customer service", "mentoring",
    "coaching", "networking", "persuasion", "innovation",
    "strategic thinking", "cultural awareness",
}


# ═══════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════

def normalize_skill(skill: str) -> str:
    """Normalize a skill string using the SKILL_SYNONYMS dictionary."""
    skill = skill.strip().lower()
    return SKILL_SYNONYMS.get(skill, skill)


def is_technical_skill(skill: str) -> bool:
    """Return True if the skill is NOT in the soft skills set."""
    return skill.strip().lower() not in SOFT_SKILLS


# ─────────────────────────────────────────────
# Resume Text Extraction
# ─────────────────────────────────────────────
def extract_text(file_path: str) -> str:
    """Extract plain text from PDF or DOCX resume files."""
    text = ""
    try:
        if file_path.lower().endswith(".pdf"):
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        elif file_path.lower().endswith(".docx"):
            text = docx2txt.process(file_path)
        else:
            raise ValueError("Unsupported file format. Please upload PDF or DOCX.")
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from resume: {str(e)}")

    if not text or not text.strip():
        raise ValueError("Could not extract any text from the uploaded file. Please check the file.")

    return text


# ─────────────────────────────────────────────
# Text Preprocessing
# ─────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """Lowercase, clean, tokenize, and remove stopwords."""
    text = text.lower()
    # Keep alphanumeric characters, spaces, +, #, -, .
    text = re.sub(r'[^a-zA-Z0-9\s+#\-.]', ' ', text)
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered = [w for w in words if w not in stop_words]
    return " ".join(filtered)


# ─────────────────────────────────────────────
# Skill Extraction (with normalization + soft skill filter)
# ─────────────────────────────────────────────
def extract_skills(text: str) -> list:
    """
    Extract technical skills from text.
    - Normalizes synonyms to canonical names.
    - Filters out soft skills.
    - Returns a deduplicated list of canonical skill names.
    """
    found_skills = set()

    # Build full match list from known skills + synonym keys
    all_candidates = set(all_skills) | set(SKILL_SYNONYMS.keys())

    for skill in all_candidates:
        escaped = re.escape(skill)

        # Special handling for 'c' to avoid matching c++ or c#
        if skill == 'c':
            pattern = r'\bc\b(?![+#])'
        else:
            if skill[-1].isalnum():
                pattern = rf'\b{escaped}\b'
            else:
                pattern = rf'\b{escaped}(?:\b|\s|$|[.,;])'

            if skill[0].isalnum():
                pattern = rf'\b{pattern}'
            else:
                pattern = rf'(?:\b|\s|^){pattern}'

        if re.search(pattern, text):
            canonical = normalize_skill(skill)
            if is_technical_skill(canonical):
                found_skills.add(canonical)

    return sorted(list(found_skills))


# ─────────────────────────────────────────────
# Resume Classification (ML Model)
# ─────────────────────────────────────────────
def predict_category(resume_text: str) -> str:
    """Predict the resume job category using the trained Naive Bayes model."""
    vector = vectorizer.transform([resume_text])
    prediction = model.predict(vector)
    return prediction[0]


# ═══════════════════════════════════════════════════════
#  MATCH SCORE (single unified formula – used everywhere)
# ═══════════════════════════════════════════════════════

def calculate_match_score(resume_skills: list, jd_skills: list) -> dict:
    """
    Calculate skill match score between resume and job description.

    Formula: (Matched Technical Skills / Total Required Technical Skills) × 100

    Returns a dict with:
        - score (float): match percentage
        - matched (list): skills present in both
        - missing (list): required skills not in resume
        - additional (list): resume skills not required by JD
    """
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    matched = sorted(list(resume_set & jd_set))
    missing = sorted(list(jd_set - resume_set))
    additional = sorted(list(resume_set - jd_set))

    if len(jd_set) == 0:
        score = 0.0
    else:
        score = round((len(matched) / len(jd_set)) * 100, 2)

    return {
        "score": score,
        "matched": matched,
        "missing": missing,
        "additional": additional,
        "total_required": len(jd_set),
        "matched_count": len(matched),
    }


# ═══════════════════════════════════════════════════════
#  SKILL GAP CHART (uses exact match score values)
# ═══════════════════════════════════════════════════════

def generate_skill_gap_chart(matched_count: int, missing_count: int):
    """
    Generate a pie chart using the exact same values used for the match score.
    Saves to static/chart.png.
    """
    if matched_count == 0 and missing_count == 0:
        matched_count, missing_count = 0, 1  # fallback to avoid empty chart

    labels = [f"Matched ({matched_count})", f"Missing ({missing_count})"]
    values = [matched_count, missing_count]
    colors_list = ['#22c55e', '#ef4444']
    explode = (0.05, 0.05)

    fig, ax = plt.subplots(figsize=(6, 6), facecolor='white')
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels,
        autopct='%1.1f%%',
        colors=colors_list,
        explode=explode,
        startangle=140,
        wedgeprops=dict(edgecolor='white', linewidth=2),
    )

    for text in texts:
        text.set_fontsize(13)
        text.set_fontweight('bold')
    for autotext in autotexts:
        autotext.set_fontsize(12)
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    ax.set_title("Skill Gap Analysis", fontsize=16, fontweight='bold', pad=20, color='#1f2937')

    plt.tight_layout()
    plt.savefig("static/chart.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════
#  RESUME STRENGTH SCORE (9 independent dimensions)
# ═══════════════════════════════════════════════════════

def calculate_strength_score(resume_text: str, resume_skills: list) -> dict:
    """
    Calculate Resume Strength Score based on 9 independent dimensions.
    Returns a dict with individual scores, total (out of 100), and rating.
    """
    text = resume_text.lower()
    dimensions = {}
    total = 0

    # 1. Contact Information (12 pts)
    contact_score = 0
    if re.search(r'[\w\.-]+@[\w\.-]+', resume_text):
        contact_score += 6   # has email
    if re.search(r'[\+\(]?[\d\s\-\(\)]{10,}', resume_text):
        contact_score += 6   # has phone
    dimensions["Contact Info"] = {"score": contact_score, "max": 12}
    total += contact_score

    # 2. Technical Skills (15 pts)
    skill_count = len(resume_skills)
    if skill_count >= 12:
        skill_score = 15
    elif skill_count >= 8:
        skill_score = 12
    elif skill_count >= 5:
        skill_score = 9
    elif skill_count >= 3:
        skill_score = 6
    else:
        skill_score = 2
    dimensions["Technical Skills"] = {"score": skill_score, "max": 15}
    total += skill_score

    # 3. Education (12 pts)
    edu_keywords = ["b.tech", "btech", "b.e", "bachelor", "master", "mtech",
                    "m.tech", "degree", "education", "university", "college",
                    "cgpa", "gpa", "phd", "diploma"]
    edu_score = 12 if any(k in text for k in edu_keywords) else 0
    dimensions["Education"] = {"score": edu_score, "max": 12}
    total += edu_score

    # 4. Projects (12 pts)
    proj_keywords = ["project", "projects", "built", "developed", "implemented",
                     "created", "designed"]
    proj_score = 12 if any(k in text for k in proj_keywords) else 0
    dimensions["Projects"] = {"score": proj_score, "max": 12}
    total += proj_score

    # 5. Experience (12 pts)
    exp_keywords = ["experience", "internship", "intern", "worked", "employed",
                    "work experience", "job", "position", "role"]
    exp_score = 12 if any(k in text for k in exp_keywords) else 0
    dimensions["Experience"] = {"score": exp_score, "max": 12}
    total += exp_score

    # 6. Certifications (8 pts)
    cert_keywords = ["certification", "certificate", "certified", "coursera",
                     "udemy", "nptel", "edx", "linkedin learning", "google",
                     "microsoft certified", "aws certified"]
    cert_score = 8 if any(k in text for k in cert_keywords) else 0
    dimensions["Certifications"] = {"score": cert_score, "max": 8}
    total += cert_score

    # 7. ATS Keywords (10 pts)
    ats_keywords = ["objective", "summary", "profile", "professional summary",
                    "career objective", "key skills", "technical skills",
                    "achievements", "accomplishments", "responsibilities"]
    ats_found = sum(1 for k in ats_keywords if k in text)
    ats_score = min(ats_found * 2, 10)
    dimensions["ATS Keywords"] = {"score": ats_score, "max": 10}
    total += ats_score

    # 8. Resume Structure (10 pts)
    structure_keywords = ["education", "experience", "skills", "projects",
                          "certifications", "objective", "summary"]
    sections_found = sum(1 for k in structure_keywords if k in text)
    structure_score = min(sections_found * 2, 10)  # 2 pts per section, max 10
    dimensions["Resume Structure"] = {"score": structure_score, "max": 10}
    total += structure_score

    # 9. Resume Completeness (9 pts) — length heuristic
    word_count = len(resume_text.split())
    if word_count >= 400:
        completeness_score = 9
    elif word_count >= 250:
        completeness_score = 6
    elif word_count >= 100:
        completeness_score = 3
    else:
        completeness_score = 0
    dimensions["Completeness"] = {"score": completeness_score, "max": 9}
    total += completeness_score

    # Rating label
    total = min(total, 100)
    if total >= 90:
        rating = "Excellent"
        rating_class = "success"
    elif total >= 75:
        rating = "Good"
        rating_class = "info"
    elif total >= 50:
        rating = "Average"
        rating_class = "warning"
    else:
        rating = "Needs Improvement"
        rating_class = "danger"

    return {
        "score": total,
        "rating": rating,
        "rating_class": rating_class,
        "dimensions": dimensions,
    }


# ═══════════════════════════════════════════════════════
#  COURSE RECOMMENDATIONS (50+ skills, with provider info)
# ═══════════════════════════════════════════════════════

# Extended course map: skill → {"title": ..., "provider": ...}
COURSE_MAP = {
    "python":           {"title": "Python for Everybody", "provider": "Coursera"},
    "sql":              {"title": "The Complete SQL Bootcamp", "provider": "Udemy"},
    "machine learning": {"title": "Machine Learning Specialization", "provider": "Coursera (Andrew Ng)"},
    "deep learning":    {"title": "Deep Learning Specialization", "provider": "Coursera"},
    "tensorflow":       {"title": "TensorFlow Developer Certificate", "provider": "Coursera"},
    "pytorch":          {"title": "PyTorch for Deep Learning", "provider": "Udemy"},
    "scikit-learn":     {"title": "ML with Scikit-Learn", "provider": "NPTEL"},
    "power bi":         {"title": "Microsoft Power BI Masterclass", "provider": "Udemy"},
    "excel":            {"title": "Excel for Data Analysis", "provider": "Coursera"},
    "tableau":          {"title": "Tableau for Beginners to Advanced", "provider": "Udemy"},
    "aws":              {"title": "AWS Certified Solutions Architect", "provider": "Udemy"},
    "gcp":              {"title": "Google Cloud Professional Data Engineer", "provider": "Coursera"},
    "azure":            {"title": "AZ-900 Microsoft Azure Fundamentals", "provider": "Microsoft Learn"},
    "docker":           {"title": "Docker Mastery", "provider": "Udemy"},
    "kubernetes":       {"title": "Kubernetes for Developers", "provider": "Linux Foundation"},
    "react":            {"title": "React – The Complete Guide", "provider": "Udemy"},
    "angular":          {"title": "Angular – The Complete Guide", "provider": "Udemy"},
    "vue":              {"title": "Vue.js 3 – The Complete Guide", "provider": "Udemy"},
    "nodejs":           {"title": "Node.js – The Complete Guide", "provider": "Udemy"},
    "expressjs":        {"title": "Node.js & Express.js Bootcamp", "provider": "Udemy"},
    "mongodb":          {"title": "MongoDB for Developers", "provider": "MongoDB University"},
    "javascript":       {"title": "JavaScript Zero to Expert", "provider": "Udemy"},
    "typescript":       {"title": "TypeScript Complete Developer Guide", "provider": "Udemy"},
    "html":             {"title": "HTML & CSS Full Course", "provider": "freeCodeCamp"},
    "css":              {"title": "Advanced CSS and Sass", "provider": "Udemy"},
    "java":             {"title": "Java Programming Masterclass", "provider": "Udemy"},
    "c++":              {"title": "C++ Programming – Beginners to Advanced", "provider": "Udemy"},
    "c#":               {"title": "C# .NET Core Bootcamp", "provider": "Udemy"},
    "django":           {"title": "Django Web Framework – Full Course", "provider": "freeCodeCamp"},
    "flask":            {"title": "Flask Web Development with Python", "provider": "Udemy"},
    "pandas":           {"title": "Data Analysis with Pandas", "provider": "Coursera"},
    "numpy":            {"title": "NumPy for Scientific Computing", "provider": "NPTEL"},
    "data visualization": {"title": "Data Visualization with Python", "provider": "Coursera"},
    "statistics":       {"title": "Statistics for Data Science", "provider": "edX"},
    "nlp":              {"title": "Natural Language Processing Specialization", "provider": "Coursera"},
    "computer vision":  {"title": "Computer Vision with OpenCV and Deep Learning", "provider": "Udemy"},
    "git":              {"title": "Git & GitHub – Complete Developer Guide", "provider": "Udemy"},
    "linux":            {"title": "Linux Command Line Basics", "provider": "Coursera"},
    "devops":           {"title": "DevOps Engineer Bootcamp", "provider": "Udemy"},
    "terraform":        {"title": "HashiCorp Terraform Associate Certification", "provider": "Udemy"},
    "ansible":          {"title": "Ansible for the Absolute Beginner", "provider": "Udemy"},
    "jenkins":          {"title": "Jenkins – From Zero to Hero", "provider": "Udemy"},
    "kotlin":           {"title": "Android Development with Kotlin", "provider": "Udemy"},
    "flutter":          {"title": "Flutter & Dart – The Complete App Developer Course", "provider": "Udemy"},
    "dart":             {"title": "Dart Programming Language", "provider": "Udemy"},
    "react native":     {"title": "React Native – The Practical Guide", "provider": "Udemy"},
    "figma":            {"title": "Figma UI/UX Design Essentials", "provider": "Udemy"},
    "solidity":         {"title": "Ethereum & Solidity – Complete Developer Guide", "provider": "Udemy"},
    "web3":             {"title": "Blockchain A-Z: Build Blockchain & DeFi Apps", "provider": "Udemy"},
    "networking":       {"title": "Computer Networking – Full Course", "provider": "freeCodeCamp"},
    "cybersecurity":    {"title": "Google Cybersecurity Professional Certificate", "provider": "Coursera"},
    "penetration testing": {"title": "Penetration Testing Bootcamp", "provider": "Udemy"},
    "artificial intelligence": {"title": "AI For Everyone", "provider": "Coursera (Andrew Ng)"},
    "data structures":  {"title": "Data Structures & Algorithms", "provider": "NPTEL"},
    "algorithms":       {"title": "Algorithms Specialization", "provider": "Coursera"},
    "oops":             {"title": "Object-Oriented Programming in Python", "provider": "Coursera"},
    "dbms":             {"title": "Database Management Essentials", "provider": "Coursera"},
    "cloud computing":  {"title": "Cloud Computing Fundamentals", "provider": "edX"},
    "bootstrap":        {"title": "Bootstrap 5 Crash Course", "provider": "Traversy Media / YouTube"},
    "api":              {"title": "REST APIs with Flask and Python", "provider": "Udemy"},
    "microcontrollers": {"title": "Embedded Systems with Arduino", "provider": "Coursera"},
    "iot":              {"title": "IoT Specialization", "provider": "Coursera"},
}


def recommend_courses(missing_skills: list) -> list:
    """
    Recommend courses for each missing technical skill.
    Returns a list of unique course dicts with title and provider.
    Falls back to a generic recommendation if skill not in course map.
    """
    recommendations = []
    seen_titles = set()

    for skill in missing_skills:
        skill_lower = skill.strip().lower()
        if skill_lower in COURSE_MAP:
            course = COURSE_MAP[skill_lower].copy()
            course["skill"] = skill
        else:
            # Generic fallback
            course = {
                "title": f"Learn {skill.title()} – Complete Course",
                "provider": "Coursera / Udemy",
                "skill": skill,
            }
        # Avoid duplicate course titles
        if course["title"] not in seen_titles:
            seen_titles.add(course["title"])
            recommendations.append(course)

    return recommendations


# ═══════════════════════════════════════════════════════
#  JOB RECOMMENDATIONS (Top 5, ranked by match %)
# ═══════════════════════════════════════════════════════

def recommend_jobs(resume_skills: list, top_n: int = 5) -> list:
    """
    Recommend top N jobs from the skills dataset sorted by match percentage.
    Only uses technical skills for comparison.
    """
    resume_set = set(resume_skills)
    job_scores = []

    for _, row in skills_df.iterrows():
        role = row["Role"]
        required_skills = [normalize_skill(s.strip()) for s in row["Skills"].split(",")]
        # Filter soft skills from required list too
        required_skills = [s for s in required_skills if is_technical_skill(s)]
        required_set = set(required_skills)

        if not required_set:
            continue

        matched = resume_set & required_set
        score = round((len(matched) / len(required_set)) * 100, 1)

        job_scores.append({
            "role": role,
            "score": score,
            "matched_count": len(matched),
            "total_required": len(required_set),
        })

    # Sort by score descending, return top N
    job_scores.sort(key=lambda x: x["score"], reverse=True)
    return job_scores[:top_n]


# ═══════════════════════════════════════════════════════
#  ATS RESUME BUILDER (improved, JD-specific)
# ═══════════════════════════════════════════════════════

def build_professional_resume(
    resume_text: str,
    jd_skills: list,
    resume_skills: list,
    predicted_category: str,
    match_data: dict,
) -> dict:
    """
    Build a structured ATS-optimized resume dict tailored to the job description.
    Only includes relevant (matched) skills; lists missing skills as 'To Learn'.
    """
    # Extract contact info
    email = ""
    phone = ""
    lines = [l.strip() for l in resume_text.split("\n") if l.strip()]
    name = lines[0] if lines else "Candidate"

    email_match = re.search(r'[\w\.-]+@[\w\.-]+', resume_text)
    if email_match:
        email = email_match.group()

    phone_match = re.search(r'[\+\(]?[\d][\d\s\-\(\)]{8,}[\d]', resume_text)
    if phone_match:
        phone = phone_match.group().strip()

    # Use matched and missing from match_data
    matched_skills = match_data.get("matched", [])
    missing_skills = match_data.get("missing", [])
    additional_skills = match_data.get("additional", [])

    # Professional summary tailored to JD
    top_skills_str = ", ".join(matched_skills[:5]) if matched_skills else "various technologies"
    summary = (
        f"Results-driven {predicted_category} professional with hands-on expertise in "
        f"{top_skills_str}. Proven ability to deliver scalable solutions aligned with "
        f"industry standards. Seeking to leverage technical skills and domain knowledge "
        f"to drive impact in a dynamic team environment."
    )

    # Generate relevant project suggestions
    projects = []
    for skill in matched_skills[:3]:
        projects.append(f"{skill.title()} Application – Designed and implemented a functional "
                        f"solution leveraging {skill.title()} with real-world use cases.")
    if not projects:
        projects.append(f"{predicted_category} Portfolio Project – End-to-end implementation "
                        "demonstrating core technical competencies.")

    # Certifications extracted from resume text
    cert_pattern = re.compile(
        r'(?:certified|certificate|certification)[^\n.]{0,80}', re.IGNORECASE)
    certs_found = cert_pattern.findall(resume_text)
    certifications = [c.strip() for c in certs_found[:3]]
    if not certifications:
        certifications = [
            "Actively pursuing relevant industry certifications",
            f"Coursera / Udemy courses in {predicted_category}",
        ]

    # ATS keywords from JD skills
    ats_keywords = jd_skills[:10]

    return {
        "name": name,
        "email": email,
        "phone": phone,
        "summary": summary,
        "relevant_skills": matched_skills,
        "additional_skills": additional_skills[:8],
        "skills_to_learn": missing_skills[:6],
        "projects": projects,
        "certifications": certifications,
        "objective": (
            f"Seeking a challenging {predicted_category} role to apply expertise in "
            f"{top_skills_str} and contribute to organizational growth."
        ),
        "ats_keywords": ats_keywords,
        "category": predicted_category,
    }


# ═══════════════════════════════════════════════════════
#  PDF REPORT GENERATOR
# ═══════════════════════════════════════════════════════

def generate_pdf_report(
    score: float,
    strength_data: dict,
    category: str,
    best_job: str,
    matched_skills: list,
    missing_skills: list,
    recommended_jobs: list,
    course_recommendations: list,
    resume_text: str,
) -> str:
    """
    Generate a comprehensive PDF analysis report.
    Returns the path to the saved PDF.
    """
    pdf_path = os.path.join(REPORTS_FOLDER, "report.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Title'],
        fontSize=22, textColor=colors.HexColor('#2563eb'),
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        'CustomHeading', parent=styles['Heading2'],
        fontSize=13, textColor=colors.HexColor('#1f2937'),
        spaceBefore=15, spaceAfter=6,
    )
    body_style = ParagraphStyle(
        'CustomBody', parent=styles['BodyText'],
        fontSize=10, leading=15,
    )
    highlight_style = ParagraphStyle(
        'Highlight', parent=styles['BodyText'],
        fontSize=11, textColor=colors.HexColor('#16a34a'),
        fontName='Helvetica-Bold',
    )

    elements = []

    # Title
    elements.append(Paragraph("Resume Analysis Report", title_style))
    elements.append(Paragraph(
        "AI-Based Resume Analysis &amp; Multi-Job Recommendation System",
        body_style
    ))
    elements.append(Spacer(1, 0.5*cm))

    # ── Section 1: Key Metrics
    elements.append(Paragraph("📊 Key Metrics", heading_style))
    strength_score = strength_data.get("score", 0)
    strength_rating = strength_data.get("rating", "N/A")
    metrics_data = [
        ["Metric", "Value"],
        ["Resume Match Score", f"{score}%"],
        ["Resume Strength Score", f"{strength_score}/100 ({strength_rating})"],
        ["Resume Category", category],
        ["Best Matching Job", best_job[:80] if best_job else "N/A"],
    ]
    metrics_table = Table(metrics_data, colWidths=[7*cm, 10*cm])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2563eb')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f8faff')]),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('PADDING', (0, 0), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    elements.append(metrics_table)
    elements.append(Spacer(1, 0.5*cm))

    # ── Section 2: Matched Skills
    elements.append(Paragraph("✅ Matched Technical Skills", heading_style))
    if matched_skills:
        matched_str = "  •  ".join([s.title() for s in matched_skills])
        elements.append(Paragraph(matched_str, highlight_style))
    else:
        elements.append(Paragraph("No matched skills found.", body_style))
    elements.append(Spacer(1, 0.3*cm))

    # ── Section 3: Missing Skills
    elements.append(Paragraph("❌ Missing Technical Skills", heading_style))
    if missing_skills:
        missing_style = ParagraphStyle('Missing', parent=styles['BodyText'],
                                       fontSize=11, textColor=colors.HexColor('#dc2626'),
                                       fontName='Helvetica-Bold')
        missing_str = "  •  ".join([s.title() for s in missing_skills])
        elements.append(Paragraph(missing_str, missing_style))
    else:
        elements.append(Paragraph("No missing skills – great match!", body_style))
    elements.append(Spacer(1, 0.3*cm))

    # ── Section 4: Recommended Jobs
    elements.append(Paragraph("💼 Top Recommended Jobs", heading_style))
    if recommended_jobs:
        job_data = [["#", "Job Role", "Match Score"]]
        for i, job in enumerate(recommended_jobs[:5], 1):
            job_data.append([str(i), job["role"], f"{job['score']}%"])
        job_table = Table(job_data, colWidths=[1*cm, 10*cm, 6*cm])
        job_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#16a34a')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0fdf4')]),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 7),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
        ]))
        elements.append(job_table)
    elements.append(Spacer(1, 0.3*cm))

    # ── Section 5: Recommended Courses
    elements.append(Paragraph("🎓 Recommended Courses", heading_style))
    if course_recommendations:
        for course in course_recommendations[:8]:
            elements.append(Paragraph(
                f"• <b>{course['title']}</b> — {course['provider']}  [For: {course['skill'].title()}]",
                body_style
            ))
    else:
        elements.append(Paragraph("No courses required – all skills matched!", body_style))
    elements.append(Spacer(1, 0.3*cm))

    # ── Section 6: Resume Strength Breakdown
    elements.append(Paragraph("💪 Resume Strength Breakdown", heading_style))
    dims = strength_data.get("dimensions", {})
    if dims:
        strength_table_data = [["Dimension", "Score", "Max"]]
        for dim_name, dim_vals in dims.items():
            strength_table_data.append([
                dim_name,
                str(dim_vals["score"]),
                str(dim_vals["max"]),
            ])
        strength_table_data.append(["TOTAL", str(strength_score), "100"])
        s_table = Table(strength_table_data, colWidths=[8*cm, 4*cm, 5*cm])
        s_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#7c3aed')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#ede9fe')),
            ('FONTNAME', (0, -1), (-1, -1), 'Helvetica-Bold'),
            ('ROWBACKGROUNDS', (0, 1), (-1, -2), [colors.white, colors.HexColor('#faf5ff')]),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 7),
            ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
        ]))
        elements.append(s_table)
    elements.append(Spacer(1, 0.3*cm))

    # ── Section 7: ATS Resume Summary
    elements.append(Paragraph("📄 ATS Resume Summary", heading_style))
    snippet = resume_text[:600].replace('\n', ' ').strip()
    elements.append(Paragraph(f"{snippet}...", body_style))
    elements.append(Spacer(1, 0.5*cm))

    # Footer
    elements.append(Paragraph(
        "Generated by AI Resume Analyzer | Powered by Multinomial Naive Bayes",
        ParagraphStyle('Footer', parent=styles['Normal'],
                       fontSize=8, textColor=colors.grey, alignment=1)
    ))

    doc.build(elements)
    return pdf_path


# ═══════════════════════════════════════════════════════
#  ATS RESUME PDF GENERATOR
# ═══════════════════════════════════════════════════════

def create_ats_resume_pdf(resume_data: dict) -> str:
    """
    Generate an ATS-optimized resume PDF from the structured resume dict.
    Returns the path to the saved PDF.
    """
    pdf_path = os.path.join(REPORTS_FOLDER, "ATS_Resume.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            rightMargin=2*cm, leftMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()

    name_style = ParagraphStyle('Name', fontSize=22, fontName='Helvetica-Bold',
                                 textColor=colors.HexColor('#1f2937'), alignment=1, spaceAfter=4)
    contact_style = ParagraphStyle('Contact', fontSize=10, alignment=1,
                                    textColor=colors.HexColor('#6b7280'), spaceAfter=12)
    section_title_style = ParagraphStyle(
        'SectionTitle', fontSize=12, fontName='Helvetica-Bold',
        textColor=colors.HexColor('#2563eb'), spaceBefore=14, spaceAfter=4,
        borderPad=(0, 0, 2, 0),
    )
    body_style = ParagraphStyle('Body', fontSize=10, leading=15, spaceAfter=3)
    bullet_style = ParagraphStyle('Bullet', fontSize=10, leading=15,
                                   leftIndent=14, spaceAfter=2)

    elements = []

    # Name and contact
    elements.append(Paragraph(resume_data.get("name", "Candidate"), name_style))
    contact_parts = []
    if resume_data.get("email"):
        contact_parts.append(resume_data["email"])
    if resume_data.get("phone"):
        contact_parts.append(resume_data["phone"])
    elements.append(Paragraph(" | ".join(contact_parts), contact_style))

    # Divider
    elements.append(Table([[""]], colWidths=[17*cm],
                           style=[('LINEABOVE', (0, 0), (-1, 0), 1.5,
                                   colors.HexColor('#2563eb'))]))
    elements.append(Spacer(1, 0.3*cm))

    # Professional Summary
    elements.append(Paragraph("PROFESSIONAL SUMMARY", section_title_style))
    elements.append(Paragraph(resume_data.get("summary", ""), body_style))

    # ATS Keywords
    if resume_data.get("ats_keywords"):
        elements.append(Paragraph("ATS KEYWORDS", section_title_style))
        kw_str = " | ".join([k.title() for k in resume_data["ats_keywords"]])
        elements.append(Paragraph(kw_str, body_style))

    # Technical Skills (Relevant)
    if resume_data.get("relevant_skills"):
        elements.append(Paragraph("TECHNICAL SKILLS", section_title_style))
        skills_str = " • ".join([s.title() for s in resume_data["relevant_skills"]])
        elements.append(Paragraph(skills_str, body_style))

    # Additional Skills
    if resume_data.get("additional_skills"):
        elements.append(Paragraph("ADDITIONAL SKILLS", section_title_style))
        add_str = " • ".join([s.title() for s in resume_data["additional_skills"]])
        elements.append(Paragraph(add_str, body_style))

    # Projects
    if resume_data.get("projects"):
        elements.append(Paragraph("PROJECTS", section_title_style))
        for project in resume_data["projects"]:
            elements.append(Paragraph(f"• {project}", bullet_style))

    # Certifications
    if resume_data.get("certifications"):
        elements.append(Paragraph("CERTIFICATIONS", section_title_style))
        for cert in resume_data["certifications"]:
            elements.append(Paragraph(f"• {cert}", bullet_style))

    # Skills to Learn
    if resume_data.get("skills_to_learn"):
        elements.append(Paragraph("SKILLS TO ACQUIRE (Gap Analysis)", section_title_style))
        learn_str = " • ".join([s.title() for s in resume_data["skills_to_learn"]])
        elements.append(Paragraph(learn_str, body_style))

    # Career Objective
    elements.append(Paragraph("CAREER OBJECTIVE", section_title_style))
    elements.append(Paragraph(resume_data.get("objective", ""), body_style))

    # Footer
    elements.append(Spacer(1, 0.8*cm))
    elements.append(Table([[""]], colWidths=[17*cm],
                           style=[('LINEABOVE', (0, 0), (-1, 0), 0.5,
                                   colors.HexColor('#cbd5e1'))]))
    elements.append(Paragraph(
        "ATS-Optimized Resume | Generated by AI Resume Analyzer",
        ParagraphStyle('Footer', parent=styles['Normal'],
                       fontSize=8, textColor=colors.grey, alignment=1, spaceBefore=6)
    ))

    doc.build(elements)
    return pdf_path


# ═══════════════════════════════════════════════════════
#  FLASK ROUTES
# ═══════════════════════════════════════════════════════

@app.route("/")
def home():
    """Home page – resume upload form."""
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Main analysis route.
    Handles resume upload, skill extraction, match scoring,
    strength analysis, course & job recommendations.
    """
    # ── Validate inputs
    if "resume" not in request.files or request.files["resume"].filename == "":
        return render_template("index.html",
                               error="Please upload a resume file (PDF or DOCX).")

    job_descriptions = request.form.get("job_descriptions", "").strip()
    if not job_descriptions:
        return render_template("index.html",
                               error="Please enter at least one Job Description.")

    resume_file = request.files["resume"]
    filename = resume_file.filename
    allowed_extensions = {".pdf", ".docx"}
    file_ext = os.path.splitext(filename)[1].lower()

    if file_ext not in allowed_extensions:
        return render_template("index.html",
                               error="Unsupported file format. Please upload a PDF or DOCX file.")

    try:
        # ── Save uploaded file
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        resume_file.save(file_path)

        # ── Extract and preprocess resume text (once)
        resume_text = extract_text(file_path)
        processed_resume = preprocess_text(resume_text)

        # ── Extract resume skills (once, normalized + filtered)
        resume_skills = extract_skills(processed_resume)

        # ── Resume category prediction
        predicted_category = predict_category(processed_resume)

        # ── Resume strength score (independent of match score)
        strength_data = calculate_strength_score(resume_text, resume_skills)

        # ── Multi-JD Comparison
        jd_list = [jd.strip() for jd in job_descriptions.split("###") if jd.strip()]
        job_results = []

        for jd in jd_list:
            processed_jd = preprocess_text(jd)
            jd_skills = extract_skills(processed_jd)

            match_data = calculate_match_score(resume_skills, jd_skills)
            score = match_data["score"]

            # Recommendation label based on score
            if score >= 70:
                recommendation = "✅ Strong Fit"
                rec_class = "success"
            elif score >= 40:
                recommendation = "⚠️ Moderate Fit"
                rec_class = "warning"
            else:
                recommendation = "❌ Low Fit"
                rec_class = "danger"

            # Short JD preview (first 100 chars)
            jd_preview = jd[:100].strip() + ("..." if len(jd) > 100 else "")

            job_results.append({
                "job_description": jd,
                "jd_preview": jd_preview,
                "score": score,
                "skills": jd_skills,
                "matched": match_data["matched"],
                "missing": match_data["missing"],
                "additional": match_data["additional"],
                "matched_count": match_data["matched_count"],
                "total_required": match_data["total_required"],
                "recommendation": recommendation,
                "rec_class": rec_class,
            })

        # Sort job results by score descending
        job_results.sort(key=lambda x: x["score"], reverse=True)

        # ── Best matching job (top after sort)
        best_result = job_results[0] if job_results else {}
        best_score = best_result.get("score", 0)
        best_job = best_result.get("jd_preview", "")
        best_matched = best_result.get("matched", [])
        best_missing = best_result.get("missing", [])
        best_additional = best_result.get("additional", [])
        best_jd_skills = best_result.get("skills", [])

        # ── Skill Gap Chart (using exact match values)
        generate_skill_gap_chart(len(best_matched), len(best_missing))

        # ── Course recommendations for missing skills
        course_recommendations = recommend_courses(best_missing)

        # ── Job recommendations (Top 5, ranked)
        recommended_jobs = recommend_jobs(resume_skills)

        # ── Generate comprehensive PDF report
        pdf_path = generate_pdf_report(
            score=best_score,
            strength_data=strength_data,
            category=predicted_category,
            best_job=best_job,
            matched_skills=best_matched,
            missing_skills=best_missing,
            recommended_jobs=recommended_jobs,
            course_recommendations=course_recommendations,
            resume_text=resume_text,
        )

        return render_template(
            "result.html",
            # Core scores
            score=best_score,
            strength_data=strength_data,
            model_accuracy=model_accuracy,
            # Category
            predicted_category=predicted_category,
            # Skill analysis
            resume_skills=resume_skills,
            jd_skills=best_jd_skills,
            matched_skills=best_matched,
            missing_skills=best_missing,
            additional_skills=best_additional,
            # Job comparison
            best_job=best_job,
            job_results=job_results,
            # Recommendations
            recommended_jobs=recommended_jobs,
            course_recommendations=course_recommendations,
            # Resume text for ATS generation
            resume_text=resume_text,
            # PDF path (not used directly – download route handles it)
            pdf_path=pdf_path,
        )

    except ValueError as ve:
        return render_template("index.html", error=str(ve))
    except RuntimeError as re_err:
        return render_template("index.html", error=str(re_err))
    except Exception as e:
        return render_template("index.html",
                               error=f"An unexpected error occurred: {str(e)}")


# ─────────────────────────────────────────────
# Download PDF Report Route
# ─────────────────────────────────────────────
@app.route("/download_report")
def download_report():
    """Serve the generated PDF analysis report for download."""
    pdf_path = os.path.join(REPORTS_FOLDER, "report.pdf")
    if not os.path.exists(pdf_path):
        return "Report not found. Please analyze a resume first.", 404
    return send_file(
        pdf_path,
        as_attachment=True,
        download_name="Resume_Analysis_Report.pdf",
        mimetype="application/pdf",
    )


# ─────────────────────────────────────────────
# Generate ATS Resume Route
# ─────────────────────────────────────────────
@app.route("/generate_resume", methods=["POST"])
def generate_resume():
    """
    Generate an ATS-optimized resume for a specific job description.
    Shows a preview page before download.
    """
    resume_text = request.form.get("resume_text", "")
    target_jd = request.form.get("target_jd", "").strip()

    if not resume_text or not target_jd:
        return "Missing resume text or job description.", 400

    try:
        processed_resume = preprocess_text(resume_text)
        processed_jd = preprocess_text(target_jd)

        resume_skills = extract_skills(processed_resume)
        jd_skills = extract_skills(processed_jd)
        predicted_category = predict_category(processed_resume)

        # Use unified match score
        match_data = calculate_match_score(resume_skills, jd_skills)

        # Build structured resume
        generated_resume = build_professional_resume(
            resume_text=resume_text,
            jd_skills=jd_skills,
            resume_skills=resume_skills,
            predicted_category=predicted_category,
            match_data=match_data,
        )

        # Generate PDF
        pdf_path = create_ats_resume_pdf(generated_resume)

        return render_template(
            "resume_preview.html",
            resume=generated_resume,
            match_score=match_data["score"],
        )

    except Exception as e:
        return f"Error generating resume: {str(e)}", 500


# ─────────────────────────────────────────────
# Download ATS Resume PDF Route
# ─────────────────────────────────────────────
@app.route("/download_ats_resume")
def download_ats_resume():
    """Serve the generated ATS resume PDF for download."""
    pdf_path = os.path.join(REPORTS_FOLDER, "ATS_Resume.pdf")
    if not os.path.exists(pdf_path):
        return "ATS Resume not found. Please generate a resume first.", 404
    return send_file(
        pdf_path,
        as_attachment=True,
        download_name="ATS_Optimized_Resume.pdf",
        mimetype="application/pdf",
    )


# ─────────────────────────────────────────────
# Run Flask App
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)