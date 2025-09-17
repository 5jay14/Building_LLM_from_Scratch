from torch.utils.data import Dataset
from V_Finetuning.Instruction_Fine_Tuning.A_DataDowlnload_preprocessing import formatting_prompt_template
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.dataset = data
        self.encoded_texts = []

        for entry in data:
            instructionPlusInput = formatting_prompt_template(entry)
            response = f'\n\n###Response:\n{data['output']}'
            full_text = instructionPlusInput + response
            self.encoded_texts.append(tokenizer.encode(full_text))

    # When using the subclass of torch.utils.data.Dataset, we need to implement two special methods:
    def __getitem__(self, index):
        return self.encoded_texts[index]

    # Purpose: Defines how to get one item (a single training example) from your dataset.
    # PyTorch calls this method when the DataLoader asks for a batch.
    # The index argument is the position in the dataset.
    # If self.encoded_texts = [[101, 102], [201, 202], [301, 302]] then:
    # dataset[0]  -> [101, 102]
    # dataset[1]  -> [201, 202]

    def __len__(self):
        return len(self.data)
    # Purpose: Tells PyTorch how many items are in your dataset.
    # Without this, PyTorch wouldn’t know when to stop iterating.

# ignore_index: value used to mark positions in targets that should be ignored by the loss function

def custom_collate(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"):
    # find the longest sequence in the batch and add 1
    batch_max_length = max(len(item) + 1 for item in batch)

    # Pad and prepare inputs and targets
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        # Add an <|endoftext|> token, this is done for the first sequence also to create input target pair which is
        # input moved by 1 position to the right, this will be removed later

        # pad sequences to the max length
        padded = (new_item + [pad_token_id] * (batch_max_length - len(new_item)))
        inputs = torch.tensor(padded[:-1]) # Truncate the last token for inputs
        targets = torch.tensor(padded[1:]) # Shift +1 to the right for targets

        # New: Replace all but the first padding tokens in targets by ignore_index
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        # New: Optionally truncate to maximum sequence length
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

        # Convert list of inputs and targets to tensors and transfer to target device
    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    # The custom_collate includes code to move the input and target tensors (for example,
    # torch.stack(inputs_lst).to(device)) to a specified device, which can be either "cpu" or "cuda" (for GPUs), or
    # optionally "mps" for Macs with Apple Silicon chips.
    # Having this as part of the collate function offers the advantage of performing this device transfer process as
    # a background process outside the training loop, preventing it from blocking the GPU during model training.

    return inputs_tensor, targets_tensor

#Testing the custom collate function

inputs_1 = [0, 1, 2, 3, 4]
inputs_2 = [5, 6]
inputs_3 = [7, 8, 9]

batch = (
    inputs_1,
    inputs_2,
    inputs_3
)

inputs, targets = custom_collate(batch)
print(inputs)
print(targets)


# Calculating the cross entropy loss

# Whats the logic behind this Adjustment?
# For demonstration purposes, consider the following simple and self-contained example where each output logit can
# correspond to a potential token from the model's vocabulary
# Masking the token with -100(default) informs the model to ignore those tokens in loss calculation

# Example 1
logits_1 = torch.tensor(
    [[-1.0, 1.0],  # 1st training example
     [-0.5, 1.5]]  # 2nd training example
)

targets_1 = torch.tensor([0, 1])
loss_1 = torch.nn.functional.cross_entropy(logits_1, targets_1)
print(loss_1)  #tensor(1.1269)

logits_2 = torch.tensor(
    [[-1.0, 1.0],  #1st training example
     [-0.5, 1.5],  #2nd training example
     [-0.5,1.0]]   #3rd training example
)

targets_2 = torch.tensor([0, 1, 1])
loss_2 = torch.nn.functional.cross_entropy(logits_2, targets_2)
print(loss_2) # tensor(0.8184)

# as can be seen in the above examples, sample size has infuluence over the loss

# Replacing the 3rd sample target with -100

logits_3 = torch.tensor(
    [[-1.0, 1.0],  #1st training example
     [-0.5, 1.5],  #2nd training example
     [-0.5,1.0]]   #3rd training example
)

targets_3 = torch.tensor([0, 1, -100])
loss_3 = torch.nn.functional.cross_entropy(logits_3, targets_3)
print(loss_3) # tensor(1.1269)

# Based on this result, we can see that the resulting loss on these 3 training examples is identical to the loss we
# calculated from the 2 training examples earlier. In other words, the cross entropy loss function ignored the third
# entry in the targets_3 vector, the token ID corresponding to -100.


# In addition to masking out padding tokens, it is also common to mask out the target token IDs that correspond to the
# instruction
# By masking out the target token IDs that correspond to the instruction, the LLM cross entropy loss is only computed
# for the generated response target IDs.
# By masking out the instruction tokens, the model is trained to focus on generating accurate responses rather than
# additionally also memorizing instructions, which can help with reducing overfitting.

# a recent paper titled "Instruction Tuning With Loss Over Instructions" demonstrated that not masking the instructions
# benefits the LLM performance.