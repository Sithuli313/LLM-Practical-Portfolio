# Lab 03: Developing a Tiny Transformer Language Model

## 1. Laboratory Session
**Module:** PUSL3205 Large Language Models and Generative AI  
**Lab:** 03 - Developing a Tiny Transformer Language Model

## 2. Objective
To build a decoder-only Transformer model from scratch using PyTorch, train it on a subset of the TinyStories dataset and understand the mechanics of self-attention, token embeddings and autoregressive text generation.

## 3. Tasks and Implementation
- **Data & Preprocessing:** Loaded the `roneneldan/TinyStories` dataset via Hugging Face. Implemented a character-level tokenizer to map text to integers.
- **Architecture:** Built a configurable `TinyTransformer` with token embeddings, positional embeddings, masked multi-head self-attention, layer normalization and feed-forward networks.
- **Training:** Trained the model using the AdamW optimizer, Cross-Entropy loss and **gradient clipping** for 2,000 steps (10 epochs). 
- **Evaluation & Generation:** Monitored loss, calculated perplexity and generated text using **temperature and top-k sampling**.
- **Experimentation:** Built a smaller model (1 layer, 2 heads) to compare training efficiency and performance against the baseline (2 layers, 4 heads).

*(See the `notebooks` folder for the full PyTorch implementation).*

## 4. Results and Evidence

### Training Loss Curves
![Training Loss](screenshots/training_loss.png)
*Observation: Both training and validation loss decrease steadily, indicating the model is learning without severe overfitting.*

### Text Generation (Temperature Comparison)
![Temperature Comparison](screenshots/temperature_comparison.png)
*Observation: Lower temperature (0.4) produces safer, more repetitive text, while higher temperature (1.2) produces more creative but incoherent text.*

### Model Size Comparison
![Model Comparison](screenshots/model_comparison.png)
*Observation: The smaller model (235k parameters) trains faster but achieves a higher validation loss compared to the baseline model (433k parameters).*

## 5. Observations and Reflection
- **Model Performance:** The baseline model successfully learned basic English syntax and grammar. However, it still struggles with long-term coherence and word spelling, which is expected given the character-level tokenization and small training time.
- **Challenges:** Implementing the attention mechanism and managing tensor shapes was challenging. Additionally, generating text required careful tuning of the temperature parameter.
- **Experiment (Task 10):** By reducing the number of layers from 2 to 1 and heads from 4 to 2, the model size was almost halved (433k to 235k parameters). While it trained faster, the final validation loss was higher, proving that model depth is crucial for learning complex patterns.
- **Learning Gained:** I gained a deep understanding of how autoregressive models generate text token-by-token. I also learned how techniques like gradient clipping and temperature sampling drastically affect the stability and quality of the output.

## 6. Learning Outcomes
- Mastered the internal architecture of a decoder-only Transformer.
- Gained practical experience in PyTorch for deep learning and model training.
- Understood how to monitor training via loss curves and calculate validation perplexity.
