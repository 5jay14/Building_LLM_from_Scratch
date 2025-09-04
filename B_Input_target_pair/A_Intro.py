import tiktoken

with open(r"C:\Users\vijay\Data Science and Machine Learning\DATA\the-verdict.txt",encoding='utf-8') as f:
    text = f.read()

context_size = 4
tokenizer = tiktoken.get_encoding('gpt2')
token_id = tokenizer.encode(text)

x = token_id[:context_size]
y = token_id[1:context_size+1]


for i in range(1, context_size+1):
    context = token_id[:i]
    expected = token_id[i]
    print(context,"--->", expected)
    #print(tokenizer.decode(context),"--->", tokenizer.decode([expected]))

# Everything left of the arrow (---->) refers to the input an LLM would receive, and the token ID on the right side of
# the arrow represents the target token ID that the LLM is supposed to predict.