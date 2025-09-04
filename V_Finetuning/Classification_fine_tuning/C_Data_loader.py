from V_Finetuning.Classification_fine_tuning.B_Dataset_and_Preprocessing import SpamDataset
import tiktoken
from torch.utils.data import DataLoader

tokenizer = tiktoken.get_encoding('gpt2')

train_data = SpamDataset('train.csv', max_length=None, tokenizer=tokenizer)
test_data = SpamDataset('test.csv', max_length=None, tokenizer=tokenizer)
val_data = SpamDataset('validation.csv', max_length=None, tokenizer=tokenizer)

workers = 0
batch_size = 8

train_loader = DataLoader(train_data, batch_size, shuffle=True, num_workers=workers, drop_last=True)
test_loader = DataLoader(train_data, batch_size, shuffle=True, num_workers=workers, drop_last=True)
val_loader = DataLoader(train_data, batch_size, shuffle=True, num_workers=workers, drop_last=True)
# Can access data loader details with built in attributes
# print(f'Total batches in Training loader:{len(train_loader)}')
# print(train_loader.dataset)

for i, p in train_loader:
    pass
# print(i.shape)  # samples(rows) batches with 120 columns(dimension
# print(p.shape)  # Labels

# Batch explaination - Data we are feeding has 1494 rows combined(Tr:1045 Val:149 Tes:300)
# When  we define batches, we are saying how many lines of rows of texts it can process one time
# Considering Tr:1045, and the max length of an email is 120 token(variable). Batch size = 8
# print(int(1045/ 8)) # 130 batches
# print(f'Total batches in Training loader:{len(train_loader)}')
# print(f'Samples in each batch: {train_loader.batch_size}')
# # so the dimensions would be [batchches, samples, dimension]

# Since this is a binary problem, we can technically use one output but this is gernarl approach. We want the output
# serves the number of classes. For example, for 3 class problem, ['Tech', 'Sports', 'Education'], we will use 3
# output nodes




