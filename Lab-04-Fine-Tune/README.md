# Lab 04: Fine-Tuning an LLM using LoRA/QLoRA

## 1. Laboratory Session
**Module:** PUSL3205 Large Language Models and Generative AI  
**Lab:** 04 - Fine-Tuning an LLM using LoRA/QLoRA

## 2. Objective
To fine-tune a pre-trained Large Language Model using Parameter-Efficient Fine-Tuning (PEFT) techniques, specifically Low-Rank Adaptation (LoRA). The goal is to adapt the model to a specific domain (a university campus shop) without retraining all the model's parameters.

## 3. Tasks and Implementation
- **Environment Setup:** Verified GPU availability (Tesla T4, 14.56 GB) and installed necessary libraries (`transformers`, `peft`, `trl`, `bitsandbytes`).
- **Dataset Creation:** Curated a custom dataset of **30 question-and-answer pairs** specific to "Campus Essentials", a fictional university shop.
- **Model Selection:** Selected `Qwen/Qwen2.5-0.5B-Instruct`, a small instruction-tuned model suitable for the available GPU memory.
- **LoRA Configuration:** Configured LoRA using the PEFT library with a rank of `r=8`, targeting the attention and feed-forward projection modules (`q_proj`, `v_proj`, etc.). This reduced trainable parameters to just **0.88%** of the total model.
- **Training:** Utilized Hugging Face TRL's `SFTTrainer` for supervised fine-tuning, running for 3 epochs with a batch size of 2 and gradient accumulation.

*(See the `notebooks` folder for the full implementation).*

## 4. Results and Evidence

### Training Performance
The model was trained using FP16 precision. The training loss decreased steadily across 3 epochs, indicating successful learning of the domain-specific data.

### Model Comparison (Original vs. Fine-Tuned)
![Model Comparison](screenshots/model_comparison.png)
*Observation: The original model struggles to answer specific questions about the campus shop, often hallucinating generic answers. The fine-tuned model successfully retrieves the exact prices and policies it learned during training.*

## 5. Observations and Reflection
- **Efficiency of LoRA:** I observed that LoRA is incredibly efficient. By only training 4.3 million parameters out of 498 million, the training process took only a few minutes on a free T4 GPU, compared to hours if we were doing full fine-tuning.
- **Challenges:** Managing GPU memory was a challenge. I had to use FP16 and `gradient_checkpointing=True` in the `SFTConfig` to prevent Out-Of-Memory (OOM) errors during training.
- **Catastrophic Forgetting:** Because the dataset was very small, the model became highly specialized. While it answers shop questions perfectly, it might lose some of its general conversational abilities (a phenomenon known as catastrophic forgetting).
- **Future Improvements:** To improve this, I could use QLoRA (4-bit quantization) to save even more memory or use a larger, more diverse dataset to ensure the model retains its general knowledge.

## 6. Learning Outcomes
- Gained practical experience in preparing datasets and applying chat templates for instruction tuning.
- Mastered the use of the PEFT library to configure and inject LoRA adapters into a model.
- Successfully executed a supervised fine-tuning workflow using TRL's `SFTTrainer`.
