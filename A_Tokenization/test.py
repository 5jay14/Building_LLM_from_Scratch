from Tokenizer_V2 import SimpleTokenizer_V2
import tiktoken, importlib

text = 'Hi this is vijay kumar'

encoder = SimpleTokenizer_V2()
encoder = encoder.encode(text)
print(encoder)


tokenzier = tiktoken.get_encoding('gpt2')

tokens = tokenzier.encode(text)
print(tokens)