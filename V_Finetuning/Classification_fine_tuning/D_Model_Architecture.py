# First initialise the model and freeze the model parameters. That is the model weights should be put to non trainable

from O_GPT_Architecture.A_GPT2_Model import GPT2Model
from V_Finetuning.Classification_fine_tuning.C_Data_loader import train_data, test_data, val_data
import torch
import tiktoken
from Q_Measuring_LLM_Loss_Function.A_Helper_function import textToTokenIds, tokenIdstoText
from P_Generating_text.A_GTFOT import generate_text_simple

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
print(BASE_CONFIG)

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
input_text = tokenizer.encode( 'Do you have time?')
input_text = torch.tensor(input_text).unsqueeze(0)

with torch.no_grad():
    outputs = model(input_text)

print(outputs)
print(outputs.shape)

# So here, each word has two tokens corresponding to spam or no-spam
# and we are gonna consider the last row. Reason, last row gets attention from all the rows
# We are gonnna need to finetune only the last row. from the tensor dimension torch.Size([1, 5, 2] ==> [:,-1,:]
# ch, token, output values

print(outputs[:,-1,:])
# Distribution of probability
# Do Yes  No
# You Yes No
# Have Yes No
# Time Yes No
# We will consider the last line as it gather attention from all the before tokens


#====================-----------------------========================-----------------------------------------------
# this section will detail the process of transforming the last token into class label predictions and calculate
# the model's initial prediction accuracy.

