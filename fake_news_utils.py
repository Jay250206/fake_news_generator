import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer 
import nltk

def preprocess_text(content):
    """
    Preprocesses text using a more linguistically-aware method (lemmatization)
    and keeps numbers, as they can be important signals for real news.
    """
   
    try:
        english_stopwords = set(stopwords.words('english'))
    except LookupError:
        print("Downloading NLTK 'stopwords' package...")
        nltk.download('stopwords')
        english_stopwords = set(stopwords.words('english'))
        
    try:
        
        nltk.data.find('corpora/wordnet.zip')
    except LookupError:
        print("Downloading NLTK 'wordnet' package...")
        nltk.download('wordnet')

    lemmatizer = WordNetLemmatizer()

    if not isinstance(content, str):
        return ""

    processed_content = re.sub('[^a-zA-Z0-9]',' ', content) 
    processed_content = processed_content.lower()
    processed_content = processed_content.split()
    
   
    processed_content = [lemmatizer.lemmatize(word) for word in processed_content if not word in english_stopwords]
    
    processed_content = ' '.join(processed_content)
    return processed_content

