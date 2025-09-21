import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Get word vectors
words = list(model.wv.key_to_index.keys())
X = model.wv[words]

# Reduce to 2D for plotting
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1])

for i, word in enumerate(words):
    plt.annotate(word, (X_pca[i,0], X_pca[i,1]))

plt.show()
