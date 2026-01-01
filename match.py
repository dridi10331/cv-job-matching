import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Tuple
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Multi-language stopwords
STOPWORDS = {
    'french': {
        'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'et', 'ou',
        'mais', 'dans', 'pour', 'par', 'avec', 'sur', 'au', 'aux', 'ce',
        'cette', 'ces', 'son', 'sa', 'ses', 'notre', 'nos', 'votre', 'vos',
        'leur', 'leurs', 'qui', 'que', 'quoi', 'dont', 'où', 'en', 'est',
        'sont', 'être', 'avoir', 'fait', 'faire', 'comme', 'plus', 'tout',
        'tous', 'toute', 'toutes', 'autre', 'autres', 'même', 'aussi'
    },
    'english': {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
        'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them', 'their',
        'we', 'our', 'you', 'your', 'he', 'she', 'his', 'her', 'who', 'which',
        'what', 'where', 'when', 'how', 'all', 'each', 'every', 'both', 'few',
        'more', 'most', 'other', 'some', 'such', 'than', 'too', 'very', 'just',
        'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below'
    },
    'arabic': {
        'في', 'من', 'على', 'إلى', 'عن', 'مع', 'هذا', 'هذه', 'ذلك', 'تلك',
        'التي', 'الذي', 'هو', 'هي', 'هم', 'هن', 'أنا', 'نحن', 'أنت', 'أنتم',
        'كان', 'كانت', 'يكون', 'تكون', 'أن', 'إن', 'لا', 'ما', 'لم', 'لن',
        'قد', 'كل', 'بعض', 'غير', 'بين', 'حتى', 'إذا', 'عند', 'منذ', 'ثم'
    }
}

# Combined stopwords for all languages
ALL_STOPWORDS = set()
for lang_stops in STOPWORDS.values():
    ALL_STOPWORDS.update(lang_stops)

# Skills database for NER (Named Entity Recognition)
SKILLS_DATABASE = {
    # Programming Languages
    'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'php', 'swift',
    'kotlin', 'rust', 'scala', 'perl', 'matlab', 'r', 'julia', 'go', 'golang',
    
    # Data Science & ML
    'machine learning', 'deep learning', 'neural networks', 'tensorflow', 'pytorch',
    'keras', 'scikit-learn', 'sklearn', 'pandas', 'numpy', 'scipy', 'matplotlib',
    'seaborn', 'plotly', 'opencv', 'computer vision', 'nlp', 'natural language processing',
    'transformers', 'bert', 'gpt', 'lstm', 'rnn', 'cnn', 'yolo', 'xgboost', 'lightgbm',
    'random forest', 'regression', 'classification', 'clustering', 'reinforcement learning',
    
    # Databases
    'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'cassandra',
    'oracle', 'sqlite', 'dynamodb', 'firebase', 'neo4j',
    
    # Cloud & DevOps
    'aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes', 'jenkins', 'ci/cd',
    'terraform', 'ansible', 'linux', 'git', 'github', 'gitlab', 'bitbucket',
    
    # Web Development
    'html', 'css', 'react', 'angular', 'vue', 'node.js', 'nodejs', 'express', 'django',
    'flask', 'fastapi', 'spring', 'rest api', 'graphql', 'bootstrap', 'tailwind',
    
    # Data Tools
    'power bi', 'tableau', 'excel', 'spark', 'hadoop', 'airflow', 'kafka', 'etl',
    'data warehouse', 'data pipeline', 'data visualization', 'data analysis',
    
    # Soft Skills
    'communication', 'teamwork', 'leadership', 'problem solving', 'analytical',
    'agile', 'scrum', 'project management',
    
    # French equivalents
    'apprentissage automatique', 'apprentissage profond', 'analyse de données',
    'visualisation', 'base de données', 'développement web', 'intelligence artificielle'
}


class SkillExtractor:
    """Named Entity Recognition for technical skills"""
    
    def __init__(self):
        self.skills_db = SKILLS_DATABASE
        # Create patterns for multi-word skills
        self.multi_word_skills = [s for s in self.skills_db if ' ' in s]
        self.single_word_skills = [s for s in self.skills_db if ' ' not in s]
    
    def extract_skills(self, text: str) -> Dict:
        """
        Extract technical skills from text using pattern matching
        
        Args:
            text: Text to analyze
            
        Returns:
            Dict with found skills and categories
        """
        text_lower = text.lower()
        found_skills = set()
        
        # First check multi-word skills
        for skill in self.multi_word_skills:
            if skill in text_lower:
                found_skills.add(skill)
        
        # Then check single-word skills
        words = set(re.findall(r'\b\w+\b', text_lower))
        for skill in self.single_word_skills:
            if skill in words or skill in text_lower:
                found_skills.add(skill)
        
        # Categorize skills
        categories = self._categorize_skills(found_skills)
        
        return {
            'skills': list(found_skills),
            'count': len(found_skills),
            'categories': categories
        }
    
    def _categorize_skills(self, skills: set) -> Dict:
        """Categorize skills into groups"""
        categories = {
            'programming': [],
            'data_science': [],
            'databases': [],
            'cloud_devops': [],
            'web': [],
            'tools': [],
            'soft_skills': []
        }
        
        programming = {'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin', 'rust', 'scala', 'go', 'golang', 'r', 'matlab'}
        data_science = {'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'sklearn', 'pandas', 'numpy', 'opencv', 'nlp', 'lstm', 'rnn', 'cnn', 'yolo', 'xgboost', 'lightgbm', 'computer vision'}
        databases = {'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'oracle', 'sqlite', 'firebase'}
        cloud = {'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'terraform', 'linux', 'git', 'github'}
        web = {'html', 'css', 'react', 'angular', 'vue', 'node.js', 'nodejs', 'django', 'flask', 'fastapi', 'rest api'}
        
        for skill in skills:
            if skill in programming:
                categories['programming'].append(skill)
            elif skill in data_science:
                categories['data_science'].append(skill)
            elif skill in databases:
                categories['databases'].append(skill)
            elif skill in cloud:
                categories['cloud_devops'].append(skill)
            elif skill in web:
                categories['web'].append(skill)
            else:
                categories['tools'].append(skill)
        
        return {k: v for k, v in categories.items() if v}


# Initialize global skill extractor
skill_extractor = SkillExtractor()


class CVJobMatcher:
    """Multi-language CV-Job Matcher using NLP techniques"""
    
    def __init__(self, job_offer_text: str, language: str = 'auto'):
        """
        Initialize the matcher with job offer
        
        Args:
            job_offer_text: Full text of the job offer
            language: Language for stopwords ('french', 'english', 'arabic', 'auto')
        """
        self.job_offer = job_offer_text
        self.language = language
        self.detected_language = self._detect_language(job_offer_text) if language == 'auto' else language
        self.job_offer_clean = self._preprocess_text(job_offer_text)
        self.cvs_data = []
        
    def _detect_language(self, text: str) -> str:
        """
        Simple language detection based on character patterns
        
        Args:
            text: Text to analyze
            
        Returns:
            Detected language ('french', 'english', 'arabic')
        """
        text_lower = text.lower()
        
        # Check for Arabic characters
        arabic_pattern = re.compile(r'[\u0600-\u06FF]')
        if arabic_pattern.search(text):
            return 'arabic'
        
        # French indicators
        french_indicators = ['é', 'è', 'ê', 'à', 'ù', 'ç', 'œ', 'le ', 'la ', 'les ', 'des ', 'pour ', 'avec ']
        french_count = sum(1 for ind in french_indicators if ind in text_lower)
        
        # English indicators
        english_indicators = ['the ', 'and ', 'for ', 'with ', 'this ', 'that ', 'are ', 'was ']
        english_count = sum(1 for ind in english_indicators if ind in text_lower)
        
        if french_count > english_count:
            return 'french'
        return 'english'
    
    def _get_stopwords(self) -> set:
        """Get stopwords for current language or all languages"""
        if self.language == 'auto':
            return ALL_STOPWORDS
        return STOPWORDS.get(self.detected_language, ALL_STOPWORDS)
        
    def _extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extrait le texte d'un fichier PDF
        
        Args:
            pdf_path: Chemin vers le fichier PDF
            
        Returns:
            Texte extrait du PDF
        """
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Erreur lors de l'extraction de {pdf_path}: {e}")
        
        return text
    
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text (cleaning, normalization) - supports multiple languages
        
        Args:
            text: Raw text
            
        Returns:
            Preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Keep letters from multiple languages (Latin, Arabic, accented chars)
        text = re.sub(r'[^a-zàâäæçéèêëïîôùûüÿœ\u0600-\u06FF\s]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def _extract_keywords(self, text: str, top_n: int = 20) -> List[str]:
        """
        Extract most important keywords (multi-language support)
        
        Args:
            text: Text to analyze
            top_n: Number of keywords to extract
            
        Returns:
            List of keywords
        """
        stop_words = self._get_stopwords()
        
        words = text.split()
        filtered_words = [w for w in words if len(w) > 3 and w not in stop_words]
        
        # Count occurrences
        word_freq = Counter(filtered_words)
        
        return [word for word, _ in word_freq.most_common(top_n)]
    
    def add_cv(self, cv_path: str, candidate_name: str = None):
        """
        Add a CV for matching
        
        Args:
            cv_path: Path to PDF file
            candidate_name: Candidate name (optional)
        """
        if candidate_name is None:
            candidate_name = Path(cv_path).stem
        
        # Extract text
        cv_text = self._extract_text_from_pdf(cv_path)
        cv_clean = self._preprocess_text(cv_text)
        
        # Extract skills using NER
        skills_data = skill_extractor.extract_skills(cv_text)
        
        self.cvs_data.append({
            'name': candidate_name,
            'path': cv_path,
            'text_raw': cv_text,
            'text_clean': cv_clean,
            'skills': skills_data['skills'],
            'skills_count': skills_data['count'],
            'skills_categories': skills_data['categories']
        })
        
        print(f"CV added: {candidate_name} ({skills_data['count']} skills detected)")
    
    def add_multiple_cvs(self, cv_folder: str):
        """
        Ajoute tous les CVs d'un dossier
        
        Args:
            cv_folder: Chemin vers le dossier contenant les CVs
        """
        folder_path = Path(cv_folder)
        pdf_files = list(folder_path.glob("*.pdf"))
        
        print(f"Chargement de {len(pdf_files)} CVs...")
        
        for pdf_file in pdf_files:
            self.add_cv(str(pdf_file))
    
    def calculate_similarity_tfidf(self) -> List[Dict]:
        """
        Calcule la similarité TF-IDF entre l'offre et les CVs
        
        Returns:
            Liste des résultats triés par score
        """
        if not self.cvs_data:
            print("Aucun CV chargé!")
            return []
        
        # Préparer les documents
        documents = [self.job_offer_clean] + [cv['text_clean'] for cv in self.cvs_data]
        
        # Vectorisation TF-IDF
        vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(documents)
        
        # Calculer la similarité cosinus
        job_vector = tfidf_matrix[0:1]
        cv_vectors = tfidf_matrix[1:]
        
        similarities = cosine_similarity(job_vector, cv_vectors)[0]
        
        # Préparer les résultats
        results = []
        for i, cv in enumerate(self.cvs_data):
            results.append({
                'name': cv['name'],
                'path': cv['path'],
                'score': float(similarities[i]),
                'score_percentage': float(similarities[i] * 100)
            })
        
        # Trier par score décroissant
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results
    
    def calculate_keyword_match(self) -> List[Dict]:
        """
        Calculate matching based on common keywords
        
        Returns:
            List of results sorted by score
        """
        if not self.cvs_data:
            print("No CV loaded!")
            return []
        
        # Extract keywords from job offer
        job_keywords = set(self._extract_keywords(self.job_offer_clean, top_n=30))
        
        results = []
        for cv in self.cvs_data:
            cv_keywords = set(self._extract_keywords(cv['text_clean'], top_n=50))
            
            # Calculate intersection
            common_keywords = job_keywords.intersection(cv_keywords)
            match_score = len(common_keywords) / len(job_keywords) if job_keywords else 0
            
            results.append({
                'name': cv['name'],
                'path': cv['path'],
                'score': match_score,
                'score_percentage': match_score * 100,
                'matching_keywords': list(common_keywords),
                'total_common_keywords': len(common_keywords)
            })
        
        # Sort by score descending
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results
    
    def calculate_skill_match(self) -> List[Dict]:
        """
        Calculate matching based on NER skill extraction
        
        Returns:
            List of results with skill matching scores
        """
        if not self.cvs_data:
            print("No CV loaded!")
            return []
        
        # Extract skills from job offer
        job_skills_data = skill_extractor.extract_skills(self.job_offer)
        job_skills = set(job_skills_data['skills'])
        
        results = []
        for cv in self.cvs_data:
            cv_skills = set(cv.get('skills', []))
            
            # Calculate skill match
            common_skills = job_skills.intersection(cv_skills)
            match_score = len(common_skills) / len(job_skills) if job_skills else 0
            
            results.append({
                'name': cv['name'],
                'path': cv['path'],
                'skill_score': match_score,
                'skill_score_percentage': match_score * 100,
                'matching_skills': list(common_skills),
                'cv_skills': list(cv_skills),
                'job_skills': list(job_skills),
                'skills_categories': cv.get('skills_categories', {})
            })
        
        results.sort(key=lambda x: x['skill_score'], reverse=True)
        return results
    
    def get_combined_ranking(self, weight_tfidf: float = 0.5, weight_keywords: float = 0.2, weight_skills: float = 0.3) -> List[Dict]:
        """
        Combine all scoring methods with weights
        
        Args:
            weight_tfidf: Weight for TF-IDF score (default: 0.5)
            weight_keywords: Weight for keyword score (default: 0.2)
            weight_skills: Weight for NER skill score (default: 0.3)
            
        Returns:
            List of results sorted by combined score
        """
        tfidf_results = self.calculate_similarity_tfidf()
        keyword_results = self.calculate_keyword_match()
        skill_results = self.calculate_skill_match()
        
        # Create dictionary to combine scores
        combined = {}
        
        for result in tfidf_results:
            name = result['name']
            combined[name] = {
                'name': name,
                'path': result['path'],
                'tfidf_score': result['score'],
                'keyword_score': 0,
                'skill_score': 0
            }
        
        for result in keyword_results:
            name = result['name']
            if name in combined:
                combined[name]['keyword_score'] = result['score']
                combined[name]['matching_keywords'] = result.get('matching_keywords', [])
        
        for result in skill_results:
            name = result['name']
            if name in combined:
                combined[name]['skill_score'] = result['skill_score']
                combined[name]['matching_skills'] = result.get('matching_skills', [])
                combined[name]['cv_skills'] = result.get('cv_skills', [])
                combined[name]['skills_categories'] = result.get('skills_categories', {})
        
        # Calculate final score
        final_results = []
        for name, data in combined.items():
            final_score = (
                weight_tfidf * data['tfidf_score'] +
                weight_keywords * data['keyword_score'] +
                weight_skills * data['skill_score']
            )
            
            final_results.append({
                'name': data['name'],
                'path': data['path'],
                'final_score': final_score,
                'final_score_percentage': final_score * 100,
                'tfidf_score': data['tfidf_score'] * 100,
                'keyword_score': data['keyword_score'] * 100,
                'skill_score': data['skill_score'] * 100,
                'matching_keywords': data.get('matching_keywords', []),
                'matching_skills': data.get('matching_skills', []),
                'cv_skills': data.get('cv_skills', []),
                'skills_categories': data.get('skills_categories', {})
            })
        
        # Sort by final score descending
        final_results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return final_results
    
    def print_ranking(self, results: List[Dict], top_n: int = None):
        """
        Affiche le classement des CVs
        
        Args:
            results: Liste des résultats
            top_n: Nombre de résultats à afficher (None = tous)
        """
        if top_n:
            results = results[:top_n]
        
        print("\n" + "="*80)
        print("CLASSEMENT DES CVS")
        print("="*80)
        
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['name']}")
            print(f"   Chemin: {result['path']}")
            
            if 'final_score_percentage' in result:
                print(f"   Score Final: {result['final_score_percentage']:.2f}%")
                print(f"   - TF-IDF: {result['tfidf_score']:.2f}%")
                print(f"   - Keywords: {result['keyword_score']:.2f}%")
            else:
                print(f"   Score: {result['score_percentage']:.2f}%")
            
            if 'matching_keywords' in result and result['matching_keywords']:
                keywords_str = ', '.join(result['matching_keywords'][:10])
                print(f"   Mots-clés communs: {keywords_str}")
        
        print("\n" + "="*80)
        

