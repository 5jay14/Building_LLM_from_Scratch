from U_Loading_Pretrained_weights.A import download_and_load_gpt2
import torch
from O_GPT_Architecture.A_GPT2_Model import GPT2Model
from Q_Measuring_LLM_Loss_Function.A_Helper_function import tokenIdstoText, textToTokenIds
import numpy as np
from S_Randomness_Control.C_TopK_TS import generate

import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")


device = torch.device("cpu")

GPT_CONFIG_124M = {
    "vocab_size": 50257,  # Vocabulary size
    "context_length": 1024,  # Context length
    "emb_dim": 768,  # Embedding dimension
    "n_heads": 12,  # Number of attention heads
    "n_layers": 12,  # Number of layers
    "drop_rate": 0.0,  # Dropout rate
    "qkv_bias": True}  # Set to true as gpt2 was saved with this state.
# Bias vectors are not used anyyomre as they dont imporve the model performance


settings, params = download_and_load_gpt2(model_size='124M', models_dir='gpt2')
print(type(params['blocks']))

# print('settings', settings) # dictionary like the custom gpt architecutre we built
# print('params keys', params.keys()) # contains the keys ['blocks', 'b', 'g', 'wpe', 'wte']
# Block dictioniary contains sub dictionaries
# print('block dict keys', params['blocks'])
# print('wte',params['wte']) # these wieghts contain symantic meaning
# print('wpe',params['wpe'].shape)
# print('b',params['b'].shape) # final norm shift
# print('g', params['g'].shape) # final norm scale

#define model configurations in a dictionary for compactness

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

# Copy the base configuration and update with specific model settings
model_namme = 'gpt2-small (124M)'
new_config = GPT_CONFIG_124M.copy()
new_config.update(model_configs[model_namme])

gpt = GPT2Model(new_config)
gpt.eval()


# By default, the GPTModel instance is initialized with random weights for pretraining
# But we need to load the weights downloaded and it needs to be placed


# INTEGRATION OF DOWNLOADED WEIGHTS WITH OUR GPT CLASS
# We need to focus on the components which contains the parameter/weights
# 1. Word Embeddings 50.257 * 768
# 2. Positionial embeddings Context_Size * Emd Dim 1024 * 768
# 3. Layer Norm 1 and 2 each have Scale and Shift with 768 Dimension
# 4. Transformer block
#      1. Attentiom block(K,Q,V matrices)
#      2. Feed forward (Fully connected layer & Projecttion layer) input and output

# Starting with Attention block (Query, key and Values)
#e will first define a small assign utility function that checks whether two tensors or arrays (left and right)
# have the same dimensions or shape and returns the right tensor as trainable PyTorch parameters:

def assign_(left_param: torch.nn.Parameter, right):
    """
    Copy `right` into existing Parameter `left_param` in-place without
    creating a new Parameter (preserves ties, dtype, device).
    """
    if not isinstance(right, torch.Tensor):
        if isinstance(right, np.ndarray):
            right = torch.from_numpy(right)
        else:
            right = torch.tensor(right)

    # match dtype/device of the left parameter
    right = right.to(dtype=left_param.dtype, device=left_param.device)

    if tuple(left_param.shape) != tuple(right.shape):
        raise ValueError(f"Shape mismatch: left {tuple(left_param.shape)} vs right {tuple(right.shape)}")

    with torch.no_grad():
        left_param.copy_(right)
    return left_param


'''Step 1: Setting the model's positional and token embedding weights to those specified in params.

Step 2: Iterate over each transformer block in the model.

Step 3: The np.split function is used to divide the attention and bias weights into three equal parts for the query,
 key, and value components.

Step 4: The original GPT-2 model by OpenAI reused the token embedding weights in the output layer to reduce 
the total number of parameters, which is a concept known as weight tying.'''


def load_weights_into_gpt(gpt, params):
    # 1) Embeddings (correct attr + .weight)
    assign_(gpt.pos_embedding.weight, params['wpe'])   # (context_length, emb_dim)
    assign_(gpt.token_embedding.weight, params['wte']) # (vocab_size, emb_dim)

    # 2) Transformer blocks
    for b in range(len(params['blocks'])):
        blk = params['blocks'][b]

        # --- Attention QKV weights ---
        # OpenAI GPT-2 packs Q,K,V in the last dim; split then transpose to match PyTorch (out_features, in_features)
        q_w, k_w, v_w = np.split(blk['attn']['c_attn']['w'], 3, axis=-1)
        assign_(gpt.trf_blocks[b].att.W_query.weight, q_w.T)
        assign_(gpt.trf_blocks[b].att.W_key.weight,   k_w.T)
        assign_(gpt.trf_blocks[b].att.W_value.weight, v_w.T)

        # Biases (no transpose)
        q_b, k_b, v_b = np.split(blk['attn']['c_attn']['b'], 3, axis=-1)
        assign_(gpt.trf_blocks[b].att.W_query.bias, q_b)
        assign_(gpt.trf_blocks[b].att.W_key.bias,   k_b)
        assign_(gpt.trf_blocks[b].att.W_value.bias, v_b)

        # Output projection
        assign_(gpt.trf_blocks[b].att.out_proj.weight, blk['attn']['c_proj']['w'].T)
        assign_(gpt.trf_blocks[b].att.out_proj.bias,   blk['attn']['c_proj']['b'])

        # --- MLP (feed-forward) ---
        assign_(gpt.trf_blocks[b].ff.layers[0].weight, blk['mlp']['c_fc']['w'].T)
        assign_(gpt.trf_blocks[b].ff.layers[0].bias,   blk['mlp']['c_fc']['b'])
        assign_(gpt.trf_blocks[b].ff.layers[2].weight, blk['mlp']['c_proj']['w'].T)
        assign_(gpt.trf_blocks[b].ff.layers[2].bias,   blk['mlp']['c_proj']['b'])

        # --- LayerNorms (scale=gamma, shift=beta) ---
        assign_(gpt.trf_blocks[b].norm1.scale, blk['ln_1']['g'])
        assign_(gpt.trf_blocks[b].norm1.shift, blk['ln_1']['b'])
        assign_(gpt.trf_blocks[b].norm2.scale, blk['ln_2']['g'])
        assign_(gpt.trf_blocks[b].norm2.shift, blk['ln_2']['b'])

    # 3) Final norm + tied output head
    assign_(gpt.final_norm.scale, params['g'])
    assign_(gpt.final_norm.shift, params['b'])

    # If the model ties output head to token embeddings, either:

    # a) directly copy weights once:
    assign_(gpt.out_head.weight, params['wte'])
    # or
    # b) actually TIE them (share storage) if the model supports it:
    # gpt.out_head.weight = gpt.token_embedding.weight


load_weights_into_gpt(gpt, params)
gpt.to(device)

torch.manual_seed(123)

text1 = 'Every effort moves you'
token_ids = generate(gpt,textToTokenIds(text1,tokenizer).to(device),
                     25,new_config['context_length'],temperature=4,top_k=50)

print("Output text:\n", tokenIdstoText(token_ids, tokenizer))
print(gpt.token_embedding.weight.norm())
# print(gpt) # this prints the model architecture