"""
CV-Job Matching Web Application
Flask interface for matching CVs to job descriptions
Author: Ahmed Omar Dridi
"""

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from match import CVJobMatcher

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'pdf'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/match', methods=['POST'])
def match_cvs():
    # Get job description
    job_description = request.form.get('job_description', '')
    
    if not job_description:
        return jsonify({'error': 'Job description is required'}), 400
    
    # Get uploaded files
    files = request.files.getlist('cvs')
    
    if not files or files[0].filename == '':
        return jsonify({'error': 'Please upload at least one CV'}), 400
    
    # Save uploaded files
    saved_files = []
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            saved_files.append(filepath)
    
    if not saved_files:
        return jsonify({'error': 'No valid PDF files uploaded'}), 400
    
    try:
        # Create matcher
        matcher = CVJobMatcher(job_description)
        
        # Add CVs
        for filepath in saved_files:
            matcher.add_cv(filepath)
        
        # Get results
        results = matcher.get_combined_ranking()
        
        # Format results
        formatted_results = []
        for i, result in enumerate(results, 1):
            formatted_results.append({
                'rank': i,
                'name': result['name'],
                'final_score': round(result['final_score_percentage'], 2),
                'tfidf_score': round(result['tfidf_score'], 2),
                'keyword_score': round(result['keyword_score'], 2),
                'skill_score': round(result.get('skill_score', 0), 2),
                'matching_keywords': result.get('matching_keywords', [])[:10],
                'matching_skills': result.get('matching_skills', []),
                'cv_skills': result.get('cv_skills', []),
                'skills_categories': result.get('skills_categories', {})
            })
        
        # Cleanup uploaded files
        for filepath in saved_files:
            try:
                os.remove(filepath)
            except:
                pass
        
        return jsonify({
            'success': True,
            'total_cvs': len(results),
            'results': formatted_results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analyze', methods=['POST'])
def analyze_single():
    """Analyze a single CV against job description"""
    job_description = request.form.get('job_description', '')
    file = request.files.get('cv')
    
    if not job_description or not file:
        return jsonify({'error': 'Job description and CV are required'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Only PDF files are allowed'}), 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    try:
        matcher = CVJobMatcher(job_description)
        matcher.add_cv(filepath)
        results = matcher.get_combined_ranking()
        
        if results:
            result = results[0]
            response = {
                'success': True,
                'name': result['name'],
                'final_score': round(result['final_score_percentage'], 2),
                'tfidf_score': round(result['tfidf_score'], 2),
                'keyword_score': round(result['keyword_score'], 2),
                'matching_keywords': result.get('matching_keywords', [])
            }
        else:
            response = {'error': 'Could not analyze CV'}
        
        os.remove(filepath)
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
