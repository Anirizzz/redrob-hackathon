
#Resume Matching Engine — Redrob AI Campus Hackathon



import math
import re
from collections import defaultdict

# DATA: Skill Aliases

SKILL_ALIASES = {
    # Languages
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    # Web — Frontend
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css", "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    # Web — Backend
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql",
    "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android", "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}


# DATA: Resumes and Job Descriptions

RESUMES = {
    "Arjun Sharma":    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",
    "Priya Nair":      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",
    "Rahul Gupta":     "Java, Spring Boot, MySql, Microservices, Docker, kubernates",
    "Sneha Patel":     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",
    "Vikram Singh":    "C++, Algoritms, Data Structure, competitive programming, python",
    "Ananya Krishnan": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",
    "Karan Mehta":     "Python, Sklearn, XGboost, feature engineering, SQL, tableau",
    "Deepika Rao":     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",
    "Aditya Kumar":    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",
    "Meera Iyer":      "python, R, statistics, ML, regression, clustering, Power-BI",
}

JDS = {
    "JD-1 \u2014 Kakao (ML Engineer)":
        "python, machine learning, deep learning, tensorflow, pytorch, sql, "
        "data visualization, nlp, bert, feature engineering, statistics",
    "JD-2 \u2014 Naver (Backend Engineer)":
        "java, spring boot, mysql, postgresql, microservices, docker, kubernetes, "
        "rest api, ci/cd, redis",
    "JD-3 \u2014 Line (Frontend Engineer)":
        "javascript, react, vue, typescript, rest api, html/css, node.js, "
        "graphql, redux, jest, aws",
}

NUM_RESUMES = 10  # total resumes in the corpus (fixed)

# STEP 1: Skill Normalization

# Pre-sort multi-word aliases by length (longest first) for greedy matching.
# A "multi-word" alias is any key containing a space, slash, or hyphen.
MULTI_WORD_ALIASES = sorted(
    [key for key in SKILL_ALIASES if " " in key or "/" in key or "-" in key],
    key=len,
    reverse=True,
)

def normalize_skills(raw_string):
    """
    Normalize a comma-separated skill string:
      1. Split on commas
      2. Strip whitespace and lowercase each token
      3. Try multi-word alias match FIRST (longest match wins)
      4. Fall back to exact single-token lookup
      5. Discard tokens not found in SKILL_ALIASES
    Returns a list of canonical skill names (may contain duplicates).
    """
    tokens = [token.strip().lower() for token in raw_string.split(",")]
    canonical_skills = []

    for token in tokens:
        if not token:          # skip empty tokens from trailing commas
            continue

        matched = False

        # Priority: multi-word aliases (longest first)
        for alias in MULTI_WORD_ALIASES:
            if token == alias:
                canonical_skills.append(SKILL_ALIASES[alias])
                matched = True
                break

        # Fallback: single-token exact match
        if not matched and token in SKILL_ALIASES:
            canonical_skills.append(SKILL_ALIASES[token])

    return canonical_skills

# ============================================================
# STEP 2: Deduplicate Skills Per Resume
# ============================================================

def deduplicate(skills):
    """Remove duplicate canonical skills, preserving first-occurrence order."""
    seen = set()
    unique = []
    for skill in skills:
        if skill not in seen:
            seen.add(skill)
            unique.append(skill)
    return unique

# ============================================================
# PROCESS RESUMES: Normalize + Deduplicate
# ============================================================

resume_skills = {}
for name, raw in RESUMES.items():
    normalized = normalize_skills(raw)
    resume_skills[name] = deduplicate(normalized)

# ============================================================
# STEP 3: Build Shared Vocabulary (from resumes only)
# ============================================================

all_canonical = set()
for skills in resume_skills.values():
    all_canonical.update(skills)
vocabulary = sorted(all_canonical)   # alphabetical order

# Create index lookup for fast vector construction
vocab_index = {skill: i for i, skill in enumerate(vocabulary)}
vocab_size = len(vocabulary)

# ============================================================
# STEP 4: Compute TF-IDF Vectors for Resumes
# ============================================================

# 4a. Document frequency: how many resumes contain each skill
doc_freq = defaultdict(int)
for skills in resume_skills.values():
    for skill in set(skills):     # set() to avoid double-counting within a resume
        doc_freq[skill] += 1

# 4b. IDF: ln(10 / df)  — no smoothing
idf_values = {}
for skill in vocabulary:
    idf_values[skill] = math.log(NUM_RESUMES / doc_freq[skill])

# 4c. Build TF-IDF vector per resume
resume_vectors = {}
for name, skills in resume_skills.items():
    n = len(skills)               # number of unique skills in this resume
    vector = [0.0] * vocab_size

    for skill in skills:
        tf = 1.0 / n              # TF = 1/N after deduplication
        idx = vocab_index[skill]
        vector[idx] = tf * idf_values[skill]

    resume_vectors[name] = vector

# ============================================================
# STEP 5: Build JD Binary Vectors
# ============================================================

jd_skills = {}
jd_vectors = {}

for jd_name, raw in JDS.items():
    normalized = normalize_skills(raw)
    unique = deduplicate(normalized)
    jd_skills[jd_name] = unique

    # Binary vector: 1 if skill present AND in vocabulary, else 0
    vector = [0] * vocab_size
    for skill in unique:
        if skill in vocab_index:  # only include skills that exist in resume vocab
            vector[vocab_index[skill]] = 1

    jd_vectors[jd_name] = vector

# ============================================================
# STEP 6: Cosine Similarity
# ============================================================

def cosine_similarity(vec_a, vec_b):
    """
    Cosine(A, B) = dot(A, B) / (||A|| * ||B||)
    Returns 0.0 if either vector has zero magnitude.
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)

# ============================================================
# STEP 7: Rank and Output Top 3 Per JD
# ============================================================

def rank_candidates(jd_name, jd_vector):
    """Rank all candidates against a JD and return top 3."""
    scores = []
    for name, resume_vector in resume_vectors.items():
        score = cosine_similarity(resume_vector, jd_vector)
        scores.append((name, round(score, 2)))

    # Primary sort: score descending | Tiebreak: name ascending (alphabetical)
    scores.sort(key=lambda x: (-x[1], x[0]))
    return scores[:3]


# ============================================================
# VERIFICATION: Print intermediate values for debugging
# ============================================================

print("=" * 60)
print("STEP 1-2: Normalized & Deduplicated Resume Skills")
print("=" * 60)
for name, skills in resume_skills.items():
    print(f"  {name} ({len(skills)} skills): {skills}")

print(f"\nSTEP 3: Vocabulary ({vocab_size} skills): {vocabulary}\n")

print("=" * 60)
print("STEP 4: TF-IDF Verification (sample)")
print("=" * 60)
for sample_name in ["Sneha Patel", "Karan Mehta"]:
    skills = resume_skills[sample_name]
    n = len(skills)
    print(f"  {sample_name} (N={n}):")
    for skill in skills:
        tf = 1.0 / n
        idf = idf_values[skill]
        tfidf = tf * idf
        print(f"    {skill:25s} | TF={tf:.4f} | IDF={idf:.4f} | TF-IDF={tfidf:.4f}")

print("\n" + "=" * 60)
print("STEP 5: JD Normalized Skills")
print("=" * 60)
for jd_name, skills in jd_skills.items():
    print(f"  {jd_name}: {skills}")

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("FINAL RESULTS: Top 3 Candidates Per JD")
print("=" * 60)

for jd_name in JDS:
    top3 = rank_candidates(jd_name, jd_vectors[jd_name])
    print(jd_name)
    print(", ".join(f"{name}({score})" for name, score in top3))
    print()
