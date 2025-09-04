import tiktoken
import torch
from B_Input_target_pair.B_Implementation import createDataLoaderV1
from O_GPT_Architecture.A_GPT2_Model import GPT2Model
from P_Generating_text.A_GTFOT import generate_text_simple
from Q_Measuring_LLM_Loss_Function.A_Helper_function import textToTokenIds, tokenIdstoText
import time


device = torch.device("cpu")
print("Using device:", device)


GPT_CONFIG_124M = {
    "vocab_size": 50257,      # Vocabulary size
    "context_length": 256,    # Context length
    "emb_dim": 768,           # Embedding dimension
    "n_heads": 12,            # Number of attention heads
    "n_layers": 12,           # Number of layers
    "drop_rate": 0.1,         # Dropout rate
    "qkv_bias": False         # Query-Key-Value bias
}

torch.manual_seed(123)
model = GPT2Model(GPT_CONFIG_124M).to(device)

# ----------------------------
# Load text data
# ----------------------------
with open(r"C:\Users\vijay\Downloads\the-verdict.txt", encoding="utf-8") as text:
    data = text.read()
#print("Characters in dataset:", len(data))

tokenizer = tiktoken.get_encoding("gpt2")
total_tokens = len(tokenizer.encode(data))

train_ratio = 0.90
train_indx = int(train_ratio * len(data))
train_data = data[:train_indx]
val_data = data[train_indx:]


train_loader = createDataLoaderV1(
    txt=train_data,
    stride=256, # <========== changed to get good score
    max_length=GPT_CONFIG_124M["context_length"],
    shuffle=True,
    batch_size=2,
    drop_last=True,
    num_workers=0,
)

val_loader = createDataLoaderV1(
    txt=val_data,
    stride= 256,
    max_length=GPT_CONFIG_124M["context_length"],
    shuffle=False,
    batch_size=2,
    drop_last=False,
    num_workers=0,
)

print("Train batches:", len(train_loader), "Val batches:", len(val_loader))

# ----------------------------
# Loss helpers
# ----------------------------
def cal_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = cal_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
torch.manual_seed(123)
with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, model, device)
    val_loss = calc_loss_loader(val_loader, model, device)

# print("Initial Training loss:", train_loss)
# print("Initial Validation loss:", val_loss)


# Evaluation + generation helpers

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


# Step 1: Initialize lists to track losses and tokens seen
#
# Step 2: Start the main training loop
#
# Step 3: Reset loss gradients from previous batch iteration
#
# Step 4: Calculate loss gradients
#
# Step 5: Update model weights using loss gradients
#
# Step 6: Optional evaluation step
#
# Step 7: Print a sample text after each epoch

def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    # Initialize lists to track losses and tokens seen
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # Reset loss gradients from previous batch iteration
            loss = cal_loss_batch(input_batch, target_batch, model, device)
            loss.backward()  # Calculate loss gradients
            optimizer.step()  # Update model weights using loss gradients
            tokens_seen += input_batch.numel()  # Returns the total number of elements (or tokens) in the input_batch.
            global_step += 1

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Print a sample text after each epoch
        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_embedding.weight.shape[0]
    encoded = textToTokenIds(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            modele=model, idx=encoded,
            max_tokens=50, context_size=GPT_CONFIG_124M['context_length']
        )
    decoded_text = tokenIdstoText(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))  # Compact print format
    model.train()


start_time = time.time()

torch.manual_seed(123)
model = GPT2Model(GPT_CONFIG_124M).to(device)

# AdamW works fine on CPU
optimizer = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=0.1)

num_epochs = 100
train_losses, val_losses, tokens_seen = train_model_simple(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    device=device,
    num_epochs=num_epochs,
    eval_freq=5,
    eval_iter=5,
    start_context="Every effort moves you",
    tokenizer=tokenizer)

end_time = time.time()
print(f"Training completed in {(end_time - start_time) / 60:.2f} minutes.")