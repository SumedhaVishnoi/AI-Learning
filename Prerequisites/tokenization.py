import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

text = "I love deep learning. NLP is amazing!"

# Sentence tokenization
print(sent_tokenize(text))

# Word tokenization
print(word_tokenize(text))
