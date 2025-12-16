import re
import streamlit as st 
import json
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

#LOAD DATASET
with open('intents_updated.json',"r") as f:
    data = json.load(f)
    
intents = data['intents']

x = [] #Patterns(Questions)
y = [] #Labels(tags)
responses = {} #Response maping

for intent in intents:
    tag = intent['tag']
    for pattern in intent['patterns']:
        x.append(pattern)
        y.append(tag)
    responses[tag] = intent['responses']
    
#Preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # removes punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text

X_cleaned = [clean_text(text) for text in x]

#Vectorization
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X_cleaned)

#Training
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_vectorized, y)

#Streamlit
st.title("🎓 University Helpdesk Chatbot")

user_input = st.text_input("Ask your question here:")

if user_input:
    cleaned_input = clean_text(user_input)
    vector = vectorizer.transform([cleaned_input])
    proba = rf_model.predict_proba(vector)
    confidence = np.max(proba)
    if confidence > 0.3:
        predicted_intent = rf_model.predict(vector)[0]
        bot_response = random.choice(responses[predicted_intent])
    else:
        pattern_vectors = vectorizer.transform(X_cleaned)
        similarity = cosine_similarity(vector, pattern_vectors).flatten()
        best_match_index = np.argmax(similarity)
        best_tag = y[best_match_index]
        bot_response = random.choice(responses.get(best_tag, ["I'm not sure how to help with that."]))
    st.markdown(bot_response, unsafe_allow_html=True)