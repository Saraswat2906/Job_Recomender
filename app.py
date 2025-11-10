import pandas as pd
import re
import joblib
import numpy as np
import fitz  # This is PyMuPDF
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS  # Import CORS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

def preprocess_text(text):    
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

app = Flask(__name__)
# CORS(app)
try:
    vectorizer = joblib.load(r'job_recommender_model/tfidf_vectorizer.pkl')
    job_matrix = joblib.load(r'job_recommender_model/job_matrix.pkl')
    jobs_df = pd.read_csv(r'job_recommender_model/jobs_data.csv')
    print("--- Model and data loaded successfully! API is ready. ---")
except FileNotFoundError:
    print("--- ERROR: Model files not found! ---")
    print("Please make sure 'tfidf_vectorizer.pkl', 'job_matrix.pkl', and 'jobs_data.csv' are in the same directory.")
    # In a real app, you'd exit or handle this gracefully
    vectorizer = None
    job_matrix = None
    jobs_df = None


def get_recommendations_from_text(resume_text):
    if not vectorizer or job_matrix is None or jobs_df is None:
        return {"error": "Model is not loaded"}, 500

    # 1. Preprocess the resume text
    cleaned_resume = preprocess_text(resume_text)

    # 2. Transform the resume into a vector
    resume_vector = vectorizer.transform([cleaned_resume])

    # 3. Calculate cosine similarity
    sim_scores = cosine_similarity(resume_vector, job_matrix)
    sim_scores = sim_scores.flatten()

    # 4. Get top N job indices    
    score_threshold = 0.1 
    # Get indices of all jobs that meet the threshold
    top_job_indices = np.where(sim_scores >= score_threshold)[0]
    # Sort these indices by score in descending order
    top_job_indices = top_job_indices[np.argsort(sim_scores[top_job_indices])[::-1]]

    # 5. Format the response
    recommendations = []
    for i in top_job_indices:
        recommendations.append({
            'title': jobs_df.iloc[i]['title'],
            'description': jobs_df.iloc[i]['description'],
            'similarity_score': round(float(sim_scores[i]), 4)
        })
    return recommendations



@app.route('/')
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_resume():
    if 'resume' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['resume']
    
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if file and file.filename.endswith('.pdf'):
        try:
            # Read the file stream into PyMuPDF
            doc = fitz.open(stream=file.read(), filetype="pdf")
            
            extracted_text = ""
            for page in doc:
                extracted_text += page.get_text()
            doc.close()
            
            if not extracted_text.strip():
                return jsonify({"error": "Could not extract text from PDF. It might be an image-based PDF."}), 400

            # Now, get recommendations using the extracted text
            recommendations = get_recommendations_from_text(extracted_text)
            return jsonify(recommendations)
        
        except Exception as e:
            return jsonify({"error": f"Error processing PDF: {e}"}), 500
    else:
        return jsonify({"error": "Invalid file type. Please upload a .pdf"}), 400

# Kept for testing with Postman
@app.route('/recommend', methods=['POST'])
def recommend_jobs_text():
    data = request.json
    if 'resume_text' not in data:
        return jsonify({"error": "Missing 'resume_text' in JSON body"}), 400
    
    resume_text = data['resume_text']
    recommendations = get_recommendations_from_text(resume_text)
    return jsonify(recommendations)
if __name__ == '__main__':  
    app.run()