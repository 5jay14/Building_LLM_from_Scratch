import torch
from B_Input_target_pair.B_Implementation import createDataLoaderV1, GPTDataset_V1
with open(r"C:\Users\vijay\Data Science and Machine Learning\DATA\the-verdict.txt",encoding='utf-8') as f:
    text = f.read()

dataloader = createDataLoaderV1(txt=text, stride = 1, max_length=4, shuffle=False)
data_iter = iter(dataloader)
first_batch = next(data_iter)


input, output = first_batch
print('input\n', input)
print('output\n', output)