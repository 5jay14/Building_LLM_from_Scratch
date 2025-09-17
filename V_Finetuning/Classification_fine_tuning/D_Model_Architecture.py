# First initialise the model and freeze the model parameters. That is the model weights should be put to non trainable

from O_GPT_Architecture.A_GPT2_Model import GPT2Model
from V_Finetuning.Classification_fine_tuning.C_Data_loader import (train_data, test_data, val_data, train_loader,
                                                                   val_loader, test_loader)
import torch
import tiktoken
from Q_Measuring_LLM_Loss_Function.A_Helper_function import textToTokenIds, tokenIdstoText
from P_Generating_text.A_GTFOT import generate_text_simple

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = tiktoken.get_encoding('gpt2')
CHOOSE_MODEL = "gpt2-small (124M)"
INPUT_PROMPT = "Every effort moves"

BASE_CONFIG = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "drop_rate": 0.1,  # Dropout rate
    "qkv_bias": True  # Query-key-value bias
}

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
#print(BASE_CONFIG)

assert train_data.max_length <= BASE_CONFIG["context_length"], (
    f"Dataset length {train_data.max_length} exceeds model's context "
    f"length {BASE_CONFIG['context_length']}. Reinitialize data sets with "
    f"`max_length={BASE_CONFIG['context_length']}`")

# Reuse the GPTModel class and load_weights_into_gpt function from the previous chapter to load the downloaded
# weights into the GPT model:

from U_Loading_Pretrained_weights.A import download_and_load_gpt2
from U_Loading_Pretrained_weights.Test import load_weights_into_gpt

model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

model = GPT2Model(BASE_CONFIG)
load_weights_into_gpt(model, params)
model.eval()

# which means layers like dropout and batch normalization stop behaving randomly as they do during training
# and instead act in a fixed way, so the model produces stable and consistent outputs during inference or text
# generation.

# Checking if the model is loaded and working?
text_1 = "Every effort moves you"
token_ids = generate_text_simple(
    modele=model,
    idx=textToTokenIds(text_1, tokenizer),
    max_tokens=15,
    context_size=BASE_CONFIG["context_length"])

print(tokenIdstoText(token_ids, tokenizer))

# Layers that need fine tuning is Final output head, final transformer block and final layernorm module
# (Explaination in the page 51/52)


for param in model.parameters():  # Freezing all the model parameters. So we can train only what layer we want
    param.requires_grad = False

# We can play with True or false for these layers.

# 1. Modifying output head to produce 2 outcomes
torch.manual_seed(123)
num_classes = 2
model.out_head = torch.nn.Linear(in_features=BASE_CONFIG["emb_dim"], out_features=num_classes)

# 2. Modifying the last transformer block. Assumption is the last block has soasked in attention from all the other blocks
for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True

# 3. Modifying the layer norm block which connects to the above block
for param in model.final_norm.parameters():
    param.requires_grad = True

# lets pass an example input to the model
input_text = tokenizer.encode('Do you have time?')
input_text = torch.tensor(input_text).unsqueeze(0)

with torch.no_grad():
    outputs = model(input_text)

print(outputs)
print(outputs.shape)

# So here, each word has two tokens corresponding to spam or no-spam
# and we are gonna consider the last row. Reason, last row gets attention from all the rows
# We are gonnna need to finetune only the last row. from the tensor dimension torch.Size([1, 5, 2] ==> [:,-1,:]
# ch, token, output values

print(outputs[:, -1, :])
# Distribution of probability
# Do Yes  No
# You Yes No
# Have Yes No
# Time Yes No
# We will consider the last line as it gather attention from all the before tokens. Apply the softmax and consider the one
# with highest probability

#====================-----------------------========================-----------------------------------------------
# this section will detail the process of transforming the last token into class label predictions and calculate
# the model's initial prediction accuracy.

# Softmax is optional as we can use the Argmax for the highest prob element
probas = torch.softmax(outputs[:, -1, :], dim=1)
label = torch.argmax(probas)
print('class label', label.item())  # model is returning 0 meaning No spam


# To determine the classification accuracy, we apply the argmax-based prediction code to all examples in the dataset
# and calculate the proportion of correct predictions by defining a calc_accuracy_loader function:
# and all the sample

def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:, -1, :]  # Logits of last output token
            predicted_labels = torch.argmax(logits, dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples


train_accuracy = calc_accuracy_loader(data_loader=train_loader, model=model, num_batches=10, device=device)
test_accuracy = calc_accuracy_loader(data_loader=test_loader, model=model, num_batches=10, device=device)
val_accuracy = calc_accuracy_loader(data_loader=val_loader, model=model, num_batches=10, device=device)

print(f'Trainig accuracy: {train_accuracy * 100:.2f}%')
print(f'test accuracy: {test_accuracy * 100:2f}%')
print(f'val_accuracy: {val_accuracy * 100:2f}%')


# Note, the model accuracy is around 50% but the model is not trained though. We need to finetune the model.
# use the cross entropy to measure the loss between(true and predicted) and update the model parameters using

# using the same function from earlier, this will return the loss of a SINGLE batch
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # Logits of last output token
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss


# To calculate the loss for all batches in a data loader, we define the calc_loss_loader function similar to the classification accuracy function above
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        # Reduce the number of batches to match the total number of batches in the data loader
        # if num_batches exceeds the number of batches in the data loader
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

# Compute the initial loss for each data set
with torch.no_grad():
    train_loss = calc_loss_loader(data_loader=train_loader, model=model, num_batches=5, device=device)
    test_loss = calc_loss_loader(data_loader=test_loader, model=model, num_batches=5, device=device)
    val_loss = calc_loss_loader(data_loader=val_loader, model=model, num_batches=5, device=device)

print('loss',train_loss,test_loss,val_loss)

###FINE TUNING with BACK PROPOGATION##### refer the training loop snip

'''
Step 1: Set model to training mode

Step 2: Reset loss gradients from previous batch iteration

Step 3: Calculate loss gradients

Step 4: Update model weights using loss gradients

Step 5: New: track examples instead of tokens

Step 6: Optional evaluation step

Step 7: Calculate accuracy after each epoch'''

#Overall the same as `train_model_simple` in chapter R_Evaluating_On_Real_Dataset
def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs,eval_freq, eval_iter):
    # Initialize lists to track losses and examples seen
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad() # Reset loss gradients from previous batch iteration
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward() # Calculate loss gradients
            optimizer.step() # Update model weights using loss gradients
            examples_seen += input_batch.shape[0] # New: track examples instead of tokens
            global_step += 1

            ## 130 batches: training, eval_Freq = 50 --> after 50 batches are processed in each epoch,
            # we print train loss and val loss

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Calculate accuracy after each epoch
        train_accuracy = calc_accuracy_loader(train_loader, model, device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, num_batches=eval_iter)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


# The evaluate_model function used in the train_classifier_simple is the same as the one we used earlier
def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

#Next, we initialize the optimizer, set the number of training epochs, and initiate the training using the
# train_classifier_simple function

import time

start_time = time.time()

torch.manual_seed(123)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)

num_epochs = 5
train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
    model, train_loader, val_loader,optimizer, device, num_epochs=num_epochs, eval_freq=50, eval_iter=5)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")


import matplotlib.pyplot as plt

def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    # Plot training and validation loss against epochs
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    # Create a second x-axis for examples seen
    ax2 = ax1.twiny()  # Create a second x-axis that shares the same y-axis
    ax2.plot(examples_seen, train_values, alpha=0)  # Invisible plot for aligning ticks
    ax2.set_xlabel("Examples seen")

    fig.tight_layout()  # Adjust layout to make room
    plt.savefig(f"{label}-plot.pdf")
    plt.show()

epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses)

# based on the sharp downward slope, the model is learning well from the training data, and there is little to no
# indication of overfitting; that is, there is no noticeable gap between the training and validation set losses).

# Using the same plot_values function, let's now also plot the classification accuracies

epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label="accuracy")

# Based on the accuracy plot, the model achieves a relatively high training and validation accuracy after epochs 4 and 5.
# However, it's important to note that we previously set eval_iter=5 when using the train_classifier_simple function,
# which means our estimations of training and validation performance were based on only 5 batches for efficiency during training.
# Now, we will calculate the performance metrics for the training, validation, and test sets across the entire dataset
# by running the following code, this time without defining the eval_iter value:

train_accuracy = calc_accuracy_loader(train_loader, model, device)
val_accuracy = calc_accuracy_loader(val_loader, model, device)
test_accuracy = calc_accuracy_loader(test_loader, model, device)

print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")

# The training and test set performances are almost identical.A slight discrepancy between the training and test set
# accuracies suggests minimal overfitting of the training data. Typically, the validation set accuracy is somewhat
# higher than the test set accuracy because the model development often involves tuning hyperparameters to perform
# well on the validation set, which might not generalize as effectively to the test set. This situation is common,
# but the gap could potentially be minimized by adjusting the model's settings, such as increasing the dropout rate (
# drop_rate) or the weight_decay parameter in the optimizer configuration.

#****************************USING THE LLM AS A SPAM CLASSIFIER*********************************

# The following classify_review function follows data preprocessing steps similar to those we used in the SpamDataset
# implemented earlier in this chapter.And then, after processing text into token IDs, the function uses the model to
# predict an integer class label, similar to what we have implemented earlier, and then returns the corresponding class name:

# Step 1: Prepare inputs to the model
# Step 2: Truncate sequences if they too long
# Step 3: Pad sequences to the longest sequence
# Step 4: Add batch dimension
# Step 5: Model inference without gradient tracking
# Step 6: Logits of the last output token
# Step 7: Return the classified result

def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=50256):
    model.eval()
    # Prepare inputs to the model
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    # Note: In the book, this was originally written as pos_emb.weight.shape[1] by mistake
    # It didn't break the code but would have caused unnecessary truncation (to 768 instead of 1024)

    # Truncate sequences if they too long
    input_ids = input_ids[:min(max_length, supported_context_length)]

    # Pad sequences to the longest sequence
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0) # add batch dimension

    # Model inference
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]  # Logits of the last output token
    predicted_label = torch.argmax(logits, dim=-1).item()

    # Return the classified result
    return "spam" if predicted_label == 1 else "not spam"


text_1 = "You are a winner you have been specially selected to receive $1000 cash or a $2000 award."

print(classify_review(text_1, model, tokenizer, device, max_length=train_data.max_length))

text_2 = "You are a winner you have been specially selected to receive $1000 cash or a $2000 award."
print(classify_review(text_2, model, tokenizer, device, max_length=train_data.max_length))

# Saving the model

torch.save(model.state_dict(), 'Review_Classifier.pth')

