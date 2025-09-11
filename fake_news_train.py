import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

from fake_news_utils import preprocess_text

def train_and_save_model(fake_csv_path, real_csv_path, model_path='model.joblib', vectorizer_path='vectorizer.joblib'):
    """
    Trains the final, robust model. This version includes an adjustment to the
    classifier to make it less strict and better at generalizing to new styles of text.
    """
    print("Loading datasets...")
    
    fake_df = pd.read_csv(fake_csv_path)
    real_df = pd.read_csv(real_csv_path)

    
    fake_df['label'] = 1
    real_df['label'] = 0

    
    df = pd.concat([fake_df, real_df], ignore_index=True)
    
   
    df['combined_text'] = df['title'].fillna('') + " " + df['text'].fillna('')
    
    
    df = df.dropna(subset=['combined_text'])
    df = df.reset_index(drop=True)

    print("Preprocessing combined text data with lemmatization (this may take a few minutes)...")
    
    df['combined_text'] = df['combined_text'].apply(preprocess_text)

    
    X = df['combined_text'].values
    y = df['label'].values

    print("Vectorizing text data with n-grams...")
    vectorizer = TfidfVectorizer(max_features=7500, ngram_range=(1, 2))
    X = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print("Training the final, less strict model (PassiveAggressiveClassifier)...")
    
    model = PassiveAggressiveClassifier(max_iter=100, C=0.5, random_state=42)
    model.fit(X_train, y_train)

  
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"Final Model Test Accuracy: {test_accuracy:.4f}")

  
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

    print("\nSaving the final model and vectorizer...")
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Model and vectorizer saved successfully!")

if __name__ == '__main__':
    train_and_save_model('Fake.csv', 'True.csv')

