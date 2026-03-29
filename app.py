from flask import Flask, request, render_template, redirect, url_for
import sqlite3
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

app = Flask(__name__)

# File Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'tfidf_model.pkl')
CSV_PATH = os.path.join(BASE_DIR, 'jobs_dataset.csv')
DB_PATH = os.path.join(BASE_DIR, 'database.db')

# Load Model
try:
    vectorizer = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"❌ ERROR: Could not find {MODEL_PATH}.")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Create Tables (Added Accounts table)
    cursor.execute('''CREATE TABLE IF NOT EXISTS Accounts (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, email TEXT, password TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS Users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, email TEXT, skills TEXT, experience INTEGER)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS Jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, job_title TEXT, skills_required TEXT, description TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS Recommendations (user_id INTEGER, job_id INTEGER, score REAL)''')
    
    # Insert Sample Jobs
    cursor.execute("SELECT COUNT(*) FROM Jobs")
    if cursor.fetchone()[0] == 0:
        try:
            jobs_df = pd.read_csv(CSV_PATH)
            jobs_df.to_sql('Jobs', conn, if_exists='append', index=False)
        except Exception as e:
            pass
    conn.commit()
    conn.close()

# --- AUTHENTICATION ROUTES ---

@app.route('/', methods=['GET'])
def home():
    # Show the Login Page first
    return render_template('login.html')

@app.route('/signup', methods=['POST'])
def signup():
    name = request.form['name']
    email = request.form['email']
    password = request.form['password']

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Save the new account
    cursor.execute("INSERT INTO Accounts (name, email, password) VALUES (?, ?, ?)", (name, email, password))
    conn.commit()
    conn.close()
    
    # Send them back to the login page with a success message
    return render_template('login.html', message="Account created successfully! Please Log In.")

@app.route('/login', methods=['POST'])
def login():
    email = request.form['email']
    password = request.form['password']

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Check if the email and password match an account
    cursor.execute("SELECT * FROM Accounts WHERE email=? AND password=?", (email, password))
    account = cursor.fetchone()
    conn.close()

    if account:
        # Success! Send them to the Job Recommender
        # account[1] is the Name, account[2] is the Email from the database
        return render_template('index.html', logged_in_name=account[1], logged_in_email=account[2])
    else:
        # Failed login
        return render_template('login.html', error="Invalid Email or Password. Try again.")

# --- JOB RECOMMENDATION ROUTE ---

@app.route('/recommend', methods=['POST'])
def recommend():
    name = request.form['name']
    email = request.form['email']
    skills = request.form['skills']
    experience = request.form['experience']

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO Users (name, email, skills, experience) VALUES (?, ?, ?, ?)", (name, email, skills, experience))
    user_id = cursor.lastrowid
    conn.commit()

    jobs_df = pd.read_sql_query("SELECT * FROM Jobs", conn)
    user_vector = vectorizer.transform([skills])
    job_vectors = vectorizer.transform(jobs_df['skills_required'])
    
    similarity_scores = cosine_similarity(user_vector, job_vectors).flatten()
    jobs_df['match_score'] = (similarity_scores * 100).round(2)
    
    recommended_jobs_df = jobs_df[jobs_df['match_score'] > 0].sort_values(by='match_score', ascending=False)
    top_3_jobs = recommended_jobs_df.head(3).to_dict(orient='records')
    
    for job in top_3_jobs:
        cursor.execute("INSERT INTO Recommendations (user_id, job_id, score) VALUES (?, ?, ?)", (user_id, job['id'], job['match_score']))
    
    conn.commit()
    conn.close()
    
    return render_template('index.html', user_name=name, jobs=top_3_jobs, logged_in_name=name, logged_in_email=email)

if __name__ == '__main__':
    init_db()
    app.run(debug=True)