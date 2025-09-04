import tiktoken

text = 'Hi this is vijay kumar'
text2 = 'I am working in HGS as AM'

tokenzier = tiktoken.get_encoding('gpt2')

token_id = tokenzier.encode(text)
print(token_id)

id_backtoTokens = tokenzier.decode(token_id)
print(id_backtoTokens)