from flask import Flask, request, render_template_string, send_file, redirect, url_for, session
import sqlite3
import joblib
from PyPDF2 import PdfReader
from sklearn.metrics.pairwise import cosine_similarity
from openpyxl import Workbook
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import io

# ---------------- FLASK APP ----------------
app = Flask(__name__)
app.secret_key = "secret123"
latest_scores = []

bert_model = SentenceTransformer('all-MiniLM-L6-v2')
# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    # Users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    ''')
    # Insert default admin user
    c.execute("SELECT * FROM users WHERE username='admin'")
    if not c.fetchone():
         c.execute("INSERT INTO users (username, password) VALUES (?, ?)", ("admin", "admin123"))

    # History table
    c.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            resume TEXT,
            skills TEXT,
            score REAL,
            decision TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_data(resume, skills, score, decision):
    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    c.execute("INSERT INTO history (resume, skills, score, decision) VALUES (?, ?, ?, ?)",
              (resume, skills, score, decision))
    conn.commit()
    conn.close()

# ---------------- PDF READING ----------------
def extract_text_from_pdf(file):
    try:
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                # REMOVE encoding line completely
                 text += extracted
        return text
    except Exception as e:
        print("PDF Error:", e)
        return ""

# ---------------- SKILLS ----------------
SKILLS_DB = [
    "python", "java", "sql", "machine learning", "deep learning",
    "data analysis", "pandas", "numpy", "tensorflow", "keras",
    "excel", "power bi", "tableau", "docker"
]

def extract_skills(text):
    text = text.lower()
    return list(set([s for s in SKILLS_DB if s in text]))

def skill_gap(resume, job_desc):
    resume_skills = set(extract_skills(resume))
    job_skills = set(extract_skills(job_desc))
    missing = list(job_skills - resume_skills)
    matched = list(resume_skills & job_skills)
    return matched, missing

# ---------------- SIMILARITY ----------------
def compute_similarity(resume, job_desc):
    if not resume.strip() or not job_desc.strip():
        return 0.0

    try:
        emb1 = bert_model.encode(resume)
        emb2 = bert_model.encode(job_desc)

        similarity = cosine_similarity([emb1], [emb2])[0][0]
        return float(similarity)
    except:
        return 0.0

# ---------------- AI FEEDBACK ----------------
def generate_feedback(similarity, skill_score, missing_skills):
    feedback = []
    if similarity < 0.4:
        feedback.append("Resume content is not aligned with job description")
    if skill_score < 0.5:
        feedback.append("Skill match is low")
    if missing_skills:
        feedback.append(f"Missing skills: {', '.join(missing_skills[:5])}")
    if not feedback:
        feedback.append("Strong profile match")
    return feedback

def improve_resume_suggestions(missing_skills):
    suggestions = []
    for skill in missing_skills[:5]:
        suggestions.append(f"Consider adding experience/projects in {skill}")
    return suggestions

# ---------------- LOAD MODEL ----------------
try:
    rf_model = joblib.load('rf_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
except:
    rf_model = None
    vectorizer = None

# ---------------- RECOMMEND ----------------
def recommend_jobs(resume):
    jobs = [
        "Machine Learning Engineer Python",
        "Java Backend Developer",
        "Data Scientist AI",
        "Frontend Developer HTML CSS"
    ]
    scores = [(job, compute_similarity(resume, job)) for job in jobs]
    return sorted(scores, key=lambda x: x[1], reverse=True)[:3]

# ---------------- PROCESS ----------------
def process(resume, job_desc):
    skills = extract_skills(resume)
    similarity = compute_similarity(resume, job_desc)
    matched, missing = skill_gap(resume, job_desc)

    # ML or fallback
    if rf_model and vectorizer:
        vec = vectorizer.transform([resume + " " + job_desc])
        rank_score = float(rf_model.predict_proba(vec)[0][1])
    else:
        rank_score = similarity

    rank_score = min(rank_score * 1.3, 1)
    skill_score = len(matched) / (len(matched) + len(missing) + 1)

    final_score = 0.6 * similarity + 0.3 * skill_score + 0.1 * rank_score

    if final_score > 0.6:
        decision = "Strong Accept"
    elif final_score > 0.4:
        decision = "Accept"
    else:
        decision = "Reject"

    feedback = generate_feedback(similarity, skill_score, missing)
    suggestions = improve_resume_suggestions(missing)

    clean_resume = resume.encode("utf-8", "ignore").decode("utf-8")
    insert_data(clean_resume, str(skills), final_score, decision)

    return {
        "skills": skills,
        "similarity": round(similarity * 100, 2),
        "rank_score": round(rank_score * 100, 2),
        "final_score": round(final_score * 100, 2),
        "decision": decision,
        "matched_skills": matched,
        "missing_skills": missing,
        "feedback": feedback,
        "suggestions": suggestions,
        "recommendations": recommend_jobs(resume)
    }

# ---------------- HTML TEMPLATE ----------------
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>AI Resume Matcher</title>
<style>
body {
    margin:0;
    font-family: 'Segoe UI', sans-serif;
    background: linear-gradient(135deg, #1e3c72, #2a5298);
    color: #fff;
}
h1 { text-align:center; margin-bottom:20px; font-weight:600; }
.header { display:flex; justify-content:space-between; align-items:center; padding:15px 40px; background: rgba(0,0,0,0.2);}
.container { display:grid; grid-template-columns: 1fr 2fr 1fr; gap:20px; padding:20px 40px; }
.card { background: rgba(255,255,255,0.95); color:#333; border-radius:15px; padding:20px; box-shadow: 0 8px 25px rgba(0,0,0,0.2); transition: transform 0.2s; }
.card:hover { transform: translateY(-5px); }
textarea { width:100%; height:120px; padding:10px; border-radius:8px; border:1px solid #ccc; margin-bottom:10px; }
input[type="file"] { margin:10px 0; }
button { width:100%; padding:12px; border:none; border-radius:8px; background: linear-gradient(to right, #4facfe, #00f2fe); color:white; font-weight:bold; cursor:pointer; }
button:hover { opacity:0.9; }
table { width:100%; border-collapse: collapse; }
th { background:#2a5298; color:white; }
th, td { padding:10px; text-align:center; }
tr:nth-child(even) { background:#f2f2f2; }
.accept { color:green; font-weight:bold; }
.reject { color:red; font-weight:bold; }
.tag { display:inline-block; background:#4facfe; color:white; padding:5px 10px; border-radius:20px; margin:3px; font-size:12px; }
.stat-box { display:flex; justify-content:space-between; margin-bottom:10px; }
.stat { background:#4facfe; color:white; padding:10px; border-radius:10px; width:48%; text-align:center; }
a { color:#00f2fe; text-decoration:none; font-weight:bold; }
</style>
</head>

<body>
<div class="header">
    <h2> AI Resume Matching Dashboard</h2>
    <a href="/history">View History</a> | <a href="/logout">Logout</a>
</div>

<h1>Smart Recruitment System</h1>

<div class="container">

<!-- LEFT PANEL -->
<div class="card">
    <h3>Upload Data</h3>
    <form method="post" enctype="multipart/form-data">
        <textarea name="job" placeholder="Paste Job Description..."></textarea>
        <input type="file" name="resumes" multiple>
        <button type="submit">Run Matching</button>
    </form>
</div>

<!-- CENTER PANEL -->
<div class="card">
{% if results is not none %}
<div class="stat-box">
    <div class="stat">Total: {{results|length}}</div>
    <div class="stat">Top Score: {{results[0].final_score}}%</div>
</div>

<h3>Top Candidate</h3>
<p><b>Similarity:</b> {{results[0].similarity}}%</p>
<p class="{{'accept' if results[0].decision=='Accept' or results[0].decision=='Strong Accept' else 'reject'}}">
{{results[0].decision}}</p>

<h3>Ranking</h3>
<table>
<tr><th>Rank</th><th>Name</th><th>Score</th><th>Status</th></tr>
{% for r in results %}
<tr>
<td>{{loop.index}}</td>
<td>{{r.name}}</td>
<td>{{r.final_score}}%</td>
<td class="{{'accept' if r.decision=='Accept' or r.decision=='Strong Accept' else 'reject'}}">{{r.decision}}</td>
</tr>
{% endfor %}
</table>
{% endif %}
</div>

<!-- RIGHT PANEL -->
<div class="card">
{% if results %}
<h3>Top Skills</h3>
<p><b>Matched Skills:</b></p>
{% for s in results[0].matched_skills %}
<span class="tag">{{s}}</span>
{% endfor %}

<p><b>Missing Skills:</b></p>
{% for s in results[0].missing_skills %}
<span class="tag" style="background:red">{{s}}</span>
{% endfor %}

<h3>All Extracted Skills</h3>
<div>
{% for s in results[0].skills %}
<span class="tag">{{s}}</span>
{% endfor %}
</div>

<h3>Job Recommendations</h3>
<ul>
{% for job,score in results[0].recommendations %}
<li>{{job}} ({{(score*100)|round(1)}}%)</li>
{% endfor %}
</ul>

<h3>AI Feedback</h3>
<ul>
{% for f in results[0].feedback %}
<li>{{f}}</li>
{% endfor %}
</ul>

<h3>Resume Suggestions</h3>
<ul>
{% for s in results[0].suggestions %}
<li>{{s}}</li>
{% endfor %}
</ul>
{% endif %}
</div>

</div>
</body>
</html>
"""
ALLOWED_EXTENSIONS = {"pdf"}
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------- LOGIN PAGE ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = sqlite3.connect("data.db")
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        user = c.fetchone()
        conn.close()
        if user:
            session["user"] = username
            return redirect(url_for("home"))
        else:
            error = "Invalid credentials. Try again."

    return render_template_string("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Login - AI Resume Matcher</title>
        <style>
            body {
                margin:0;
                font-family: 'Segoe UI', sans-serif;
                background: linear-gradient(-45deg, #1e3c72, #2a5298, #4facfe, #00f2fe);
                background-size: 400% 400%;
                animation: gradientBG 15s ease infinite;
                display:flex;
                justify-content:center;
                align-items:center;
                height:100vh;
            }
            @keyframes gradientBG {
                0%{background-position:0% 50%}
                50%{background-position:100% 50%}
                100%{background-position:0% 50%}
            }
            .login-card {
                background: rgba(255,255,255,0.95);
                padding:40px;
                border-radius:20px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.3);
                text-align:center;
                width:350px;
            }
            .login-card h2 {
                margin-bottom:30px;
                color:#1e3c72;
            }
            input {
                width:100%;
                padding:12px;
                margin:10px 0;
                border-radius:8px;
                border:1px solid #ccc;
                font-size:16px;
            }
            button {
                width:100%;
                padding:12px;
                border:none;
                border-radius:8px;
                background: linear-gradient(to right, #4facfe, #00f2fe);
                color:white;
                font-weight:bold;
                font-size:16px;
                cursor:pointer;
                margin-top:10px;
            }
            button:hover {opacity:0.9;}
            .error {color:red;margin-bottom:10px;}
        </style>
    </head>
    <body>
        <div class="login-card">
            <h2>AI Resume Matcher</h2>
            {% if error %}
                <div class="error">{{ error }}</div>
            {% endif %}
            <form method="post">
                <input name="username" placeholder="Username" required><br>
                <input name="password" type="password" placeholder="Password" required><br>
                <button type="submit">Login</button>
            </form>
        </div>
    </body>
    </html>
    """, error=error)
# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---------------- HOME ----------------
@app.route("/", methods=["GET", "POST"])
def home():
    if "user" not in session:
        return redirect(url_for("login"))

    global latest_scores
    results = None

    if request.method == "POST":
        job = request.form.get("job", "")
        files = request.files.getlist("resumes")
        resumes = []
        for file in files:
            if file and file.filename.lower().endswith(".pdf"):
                text = extract_text_from_pdf(file)
                if text.strip():
                    resumes.append((file.filename, text))

        results = []
        for name, text in resumes:
            result = process(text, job)
            result["name"] = name
            results.append(result)

        results = sorted(results, key=lambda x: x["final_score"], reverse=True)
        latest_scores = [r["final_score"] for r in results]

    return render_template_string(HTML, results=results)

# ---------------- HISTORY ----------------
@app.route("/history")
def history():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    data = c.fetchall()
    conn.close()
    html = "<h2>History</h2><table border=1><tr><th>ID</th><th>Skills</th><th>Score</th><th>Decision</th></tr>"
    for row in data:
        html += f"<tr><td>{row[0]}</td><td>{row[2]}</td><td>{round(row[3]*100,2)}%</td><td>{row[4]}</td></tr>"
    html += "</table>"
    return html

# ---------------- DOWNLOAD ----------------
@app.route("/download")
def download():
    if "user" not in session:
        return redirect(url_for("login"))
    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    c.execute("SELECT * FROM history")
    data = c.fetchall()
    conn.close()
    wb = Workbook()
    ws = wb.active
    ws.append(["ID", "Skills", "Score", "Decision"])
    for row in data:
        ws.append([row[0], row[2], row[3], row[4]])
    file = io.BytesIO()
    wb.save(file)
    file.seek(0)
    return send_file(file, download_name="results.xlsx", as_attachment=True)

# ---------------- GRAPH ----------------
@app.route("/graph")
def graph():
    if "user" not in session:
        return redirect(url_for("login"))
    global latest_scores
    scores = latest_scores if latest_scores else [0]
    plt.figure()
    plt.plot(scores, marker='o')
    plt.title("Current Candidate Scores")
    plt.xlabel("Candidates")
    plt.ylabel("Score")
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()
    return send_file(img, mimetype='image/png')

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM history")
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM history WHERE decision='Accept' OR decision='Strong Accept'")
    accepted = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM history WHERE decision='Reject'")
    rejected = c.fetchone()[0]
    conn.close()
    return f"""
    <h2>Dashboard</h2>
    <p>Total Candidates: {total}</p>
    <p>Accepted: {accepted}</p>
    <p>Rejected: {rejected}</p>
    <a href='/'>Home</a> | <a href='/analytics'>Analytics</a> | <a href='/logout'>Logout</a>
    """

# ---------------- ANALYTICS ----------------
@app.route("/analytics")
def analytics():
    if "user" not in session:
        return redirect(url_for("login"))
    conn = sqlite3.connect("data.db")
    c = conn.cursor()
    c.execute("SELECT score FROM history")
    scores = [row[0] for row in c.fetchall()]
    conn.close()
    if not scores:
        scores = [0]
    plt.figure()
    plt.hist(scores, bins=10, color="#4facfe", edgecolor="#2a5298")
    plt.title("Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Number of Candidates")
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()
    return send_file(img, mimetype='image/png')

# ---------------- RUN ----------------
if __name__ == "__main__":
    init_db()
    app.run(debug=True)