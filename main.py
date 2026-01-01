from match import CVJobMatcher
# 1. Définir l'offre d'emploi
job_offer = """
Job Offer: Junior Data Scientist / ML Engineer
Company: AI Solutions, Tunisia (Remote/Hybrid)
Missions:
- Build and deploy machine learning models
- Develop deep learning solutions (CNN, LSTM, RNN)
- Create computer vision applications with YOLO and OpenCV
- Build Flask web applications and APIs
Required Skills:
- Python, SQL, Pandas, NumPy
- Scikit-learn, TensorFlow, Keras
- Machine Learning, Deep Learning
- Computer Vision: YOLO, OpenCV
- Flask, Docker
- Data visualization: Matplotlib, Seaborn
Profile:
- Engineering student or graduate in Computer Science/AI
- Portfolio with ML/DL projects on GitHub
- Experience with data analysis and model deployment
Languages: French, English, Arabic
"""
# 2. Créer le matcher
matcher = CVJobMatcher(job_offer)
# 3. Charger tous les CVs du dossier
matcher.add_multiple_cvs("./cvs")
# 4. Obtenir le classement
results = matcher.get_combined_ranking()
# 5. Afficher les 10 meilleurs
matcher.print_ranking(results, top_n=10)