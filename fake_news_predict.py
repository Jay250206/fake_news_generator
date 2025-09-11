import joblib
from fake_news_utils import preprocess_text

def predict_news(news_title, model_path='model.joblib', vectorizer_path='vectorizer.joblib'):
    """
    Loads the trained model and vectorizer to predict if a news title is fake or real.
    """
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
    except FileNotFoundError:
        print("Error: Model or vectorizer file not found.")
        print("Please run 'fake_news_train.py' first to create these files.")
        return None

    processed_title = preprocess_text(news_title)
    vectorized_title = vectorizer.transform([processed_title])
    prediction = model.predict(vectorized_title)

    return "Fake News" if prediction[0] == 1 else "Real News"

if __name__ == '__main__':
    print("--- Fake News Detector ---")
    print("Enter a news headline to check if it's real or fake.")
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\nEnter news headline: ")
        if user_input.lower() == 'exit':
            break
        if not user_input.strip():
            print("Please enter a headline.")
            continue

        result = predict_news(user_input)
        if result:
            print(f"Prediction: The news is likely {result}")
