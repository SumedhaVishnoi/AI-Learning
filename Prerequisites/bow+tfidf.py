from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

docs = ["I love NLP", "I love AI", "AI loves me"]

# Bag of Words
bow = CountVectorizer()
X_bow = bow.fit_transform(docs)
print("BoW Vocabulary:", bow.get_feature_names_out())
print("BoW Representation:\n", X_bow.toarray())

# TF-IDF
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(docs)
print("\nTF-IDF Vocabulary:", tfidf.get_feature_names_out())
print("TF-IDF Representation:\n", X_tfidf.toarray())
