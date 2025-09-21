import gensim.downloader as api

# Load pretrained Word2Vec
model = api.load("word2vec-google-news-300")  # 3M words, 300-dim vectors

# Similarity
print(model.similarity("king", "queen"))
print(model.most_similar("king"))

# Analogy
print(model.most_similar(positive=["king", "woman"], negative=["man"]))
