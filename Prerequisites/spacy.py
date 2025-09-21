# Install spacy and download a model with vectors
# pip install spacy
# python -m spacy download en_core_web_md

import spacy

# Load spaCy's medium English model (includes word embeddings)
nlp = spacy.load("en_core_web_md")

# Represent words as embeddings
word1 = nlp("king")
word2 = nlp("queen")
word3 = nlp("man")

# Compare word vectors
print("king vs queen:", word1.similarity(word2))
print("king vs man:", word1.similarity(word3))
