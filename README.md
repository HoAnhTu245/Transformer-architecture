# Vietnamese Text Summarization with Custom Transformer (Mini-LLaMA Upgrades)

This repository contains a PyTorch-based abstractive text summarization system for Vietnamese, built completely from scratch without utilizing PyTorch's high-level `nn.Transformer` classes. 

Our architecture upgrades the classic 2017 Transformer baseline to a modern, state-of-the-art **"Mini-LLaMA"** style architecture, integrating advanced deep learning techniques to maximize summarization performance and prevent overfitting on mid-sized datasets.

---

## 🚀 Key Highlights & Architectural Upgrades

Compared to the standard Transformer (Vaswani et al., 2017), our model implements several major architectural and optimization improvements:

1. **Pre-Layer Normalization (Pre-LN)**: Placing Layer Normalization before the attention and feed-forward blocks instead of after (Post-LN), facilitating smoother gradient flow and more stable training.
2. **SwiGLU (Swish-Gated Linear Unit) Activation**: Replaced the traditional ReLU-based FFN with a SwiGLU activation block (using PyTorch's `nn.SiLU` / Swish), enhancing non-linear representative capacity within the feed-forward layers.
3. **RMSNorm (Root Mean Square Normalization)**: Standard `nn.LayerNorm` is replaced with custom `RMSNorm` (Zhang and Sennrich, 2019) to eliminate mean-centering computation, improving training speed by 10% to 50% without dropping quality.
4. **Weight Tying (Shared Weight Matrices)**: Shared the weight matrices of the Encoder input embeddings, Decoder input embeddings, and Decoder output linear projection (`fc_out`). This reduces parameters by **3.8M** (68.6M down to 64.9M), serving as a powerful regularizer against overfitting.
5. **AdamW Optimizer & Label Smoothing**: Swapped standard Adam for AdamW (decoupled weight decay = 0.01) and used Label Smoothing (0.1) to prevent the model from becoming overly confident.

---

## 📂 Project Structure

```text
├── checkpoints/          # Saved model weights (best_model.pt)
├── data/                 # Raw dataset files (.parquet)
├── logs/                 # Training logs (loss_log.json) and loss curve plots
├── attention.py          # Custom Multi-Head Attention implementation
├── config.py             # Environment-aware Configuration class (dataclass)
├── dataset.py            # PyTorch Dataset and DataLoader for Vietnamese Parquet data
├── encoder.py            # Custom Transformer Encoder Stack (RMSNorm + SwiGLU)
├── decoder.py            # Custom Transformer Decoder Stack with Cross-Attention
├── transformer.py        # Sequence-to-Sequence Transformer Assembly with Weight Tying
├── tokenizer.py          # Custom Whitespace/Regex Vietnamese Tokenizer & Vocab Builder
├── train.py              # Main training script (AdamW, Warmup Scheduler, Gradient Clip)
├── evaluate.py           # Evaluation script generating ROUGE metrics and samples
└── plot_loss.py          # Script to generate loss curves from JSON logs
