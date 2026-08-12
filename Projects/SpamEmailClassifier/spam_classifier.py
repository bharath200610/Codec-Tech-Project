import pandas as pd
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Download NLTK data
nltk.download('punkt')

# Load dataset
df = pd.read_csv('spam.csv', encoding='latin-1')

# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Convert labels to numbers
df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

print("\nDataset Summary:")
print(df['label'].value_counts())

# Features and target
X = df['message']
y = df['label']

# Better TF-IDF configuration
vectorizer = TfidfVectorizer(
    stop_words='english',
    lowercase=True,
    ngram_range=(1, 2),
    max_features=5000
)

X = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print("\n===== MODEL PERFORMANCE =====")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")
print("=============================")

# Interactive testing
while True:

    msg = input("\nEnter message (type exit to quit): ")

    if msg.lower() == "exit":
        print("Program terminated.")
        break

    msg_vector = vectorizer.transform([msg])

    prediction = model.predict(msg_vector)[0]

    spam_probability = model.predict_proba(msg_vector)[0][1]

    print(f"Spam Probability: {spam_probability:.2%}")

    if spam_probability >= 0.50:
        print("Result: SPAM")
    else:
        print("Result: NOT SPAM")