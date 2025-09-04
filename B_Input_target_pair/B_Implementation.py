"""
before we can turn the tokens into embeddings: we need to implement an efficient data loader that iterates over the input
dataset and returns the inputs and targets as PyTorch tensors, which can be thought of as multidimensional arrays
For the efficient data loader implementation, we will use PyTorch's built-in Dataset and DataLoader classes.

First we need to implement Dataset which specifies how data is loaded and processed before we can instantiate the dataloaders

"""

import tiktoken, torch
from torch.utils.data import Dataset, DataLoader

# class that produces input and target tensors
class GPTDataset_V1(Dataset):
    def __init__(self, txt, stride, max_length, tokenizer):
        super().__init__()
        self.input_ids = []
        self.target_ids = []

        #tokenize the entire text
        token_ids = tokenizer.encode(text=txt, allowed_special={"<|endoftext|>"})
        print('Successfully encoded')

        #using a sliding window mechanism to chunk the book into overlapping sequences of max_length
        for i in range(0, len(token_ids) - max_length, stride): # minus max length is because the last batch will include the context slide so we dont need to spill over the dataset
            input_chunk = token_ids[i:i + max_length]
            output_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(output_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
    # this method returns the input and output rows of the tensor based on given index, ex = 0, 1st row of input and tartger tensor
    # data loader will use this method to feed the data for processing

# Following code will use the above class to run batches in parallel via Pytorch Dataloader
def createDataLoaderV1(txt, stride, max_length=256, batch_size=8, shuffle = True,num_workers = 0, drop_last = True):

    #1 Initiate tokenizer
    tokenizer = tiktoken.get_encoding('gpt2')

    #2 Create dataset
    dataset = GPTDataset_V1(txt=txt, stride=stride, max_length=max_length, tokenizer=tokenizer)

    #3 Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size= batch_size,
        #IMP, how many CPU needs to run batches parallely to be processed at a time before updting parameters
        # See in test class, how many tensors are input and output
        shuffle = shuffle, #shuffles dataset order when batches are created usefull for generalisation
        drop_last=drop_last,# drop, if the last batch is shorter than the specified batch size to prevent loss spike during training
        num_workers = num_workers) # number of CPU processes for preprocessing
    print('Data is processed and loaded')
    return dataloader