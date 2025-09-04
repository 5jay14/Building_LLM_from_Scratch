This project was part of my self-learning on how Large Language Models work. I built a GPT-style model with around 124M parameters in PyTorch to understand the basics of tokenization, attention and transformers. I also tried out fine-tuning on smaller datasets and experimented with loading pretrained GPT-2 weights to see how they compared. The main goal was to learn by building and get a deeper understanding of how these models are structured and trained

Here's what covered: 
• Tokenization and preparing text data
• Building embeddings for tokens and positions
• Implementing multi-head causal self-attention
• Creating feed-forward layers, residual/shortcut connections and stacking transformer blocks
• Applying layer normalization (scale & shift)
• Writing a custom DataLoader to batch and feed sequences into the model
• Controlling randomness using Top-k and Temperature
• Setting up a training loop for text generation
• Measuring training loss and tracking performance over time
• Saving and loading model checkpoints to continue training or run inference later
• Fine-tuning the model on smaller datasets
• Loading and testing with pretrained GPT-2 weights
• Comparing results between scratch-built and pretrained models
