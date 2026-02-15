import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1. Load Data
try:
    data = pd.read_csv('training_data.csv')
except:
    # Fallback if CSV is missing
    data = pd.DataFrame({
        'text': ['login fail', 'payment error', 'ad broken'], 
        'category': ['Account', 'Billing', 'Technical']
    })

# 2. Train Model
# Convert text to numbers (Vectorization) -> Train Classifier
model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(data['text'], data['category'])

def predict_ticket(ticket_text):
    category = model.predict([ticket_text])[0]
    print(f"Ticket: '{ticket_text}'")
    print(f"➡️ Assigned To: {category} Team\n")

if __name__ == "__main__":
    # Test with new, unseen issues
    predict_ticket("My mastercard was declined")
    predict_ticket("I can't access the dashboard")
    predict_ticket("The website is down")