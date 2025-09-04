# using a pretraied word2vec model which is trained on google news. It has 300 dimension
import gensim.downloader as api

model = api.load('word2vec-google-news-300')
word_vectors = model # its a dictionary which holds words and corresponding 300d vector
print(word_vectors['computer']) # gives the vector embedding
print(word_vectors.most_similar(positive = ['king','woman'], negative= ['man'],topn=10)) # prints the relative words
print(word_vectors.most_similar('mouse'))
print(word_vectors.similarity('man', 'women')) # prints the score of how relative these words are

