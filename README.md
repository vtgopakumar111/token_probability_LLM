# ============================================
# STEP 0 — Install required libraries
# ============================================
!pip install transformers accelerate sentencepiece torch --quiet

# ============================================
# STEP 1 — Load tokenizer & model (Llama-3.2-1B)
# ============================================
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import math

model_name = "meta-llama/Llama-3.2-1B-Instruct"  # small, fast, works in Colab

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

# ============================================
# STEP 2 — Enter your prompt here
# ============================================
prompt = "WHERE ARE YOU"

# ============================================
# STEP 3 — Tokenize & run forward pass
# ============================================
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model(**inputs)

logits = output.logits
next_logits = logits[0, -1, :]          # only next token
probs = torch.softmax(next_logits, dim=0)

# ============================================
# STEP 4 — Show top-10 predicted next tokens
# ============================================
top_k = 10
top_probs, top_idxs = torch.topk(probs, top_k)

print(f"\nPrompt: {prompt!r}\n")
print("Top 10 Next-Word Probabilities:\n")
print(f"{'Rank':<5} {'Token':<15} {'Probability'}")
print("-" * 35)

for i in range(top_k):
    token_id = top_idxs[i].item()
    token_text = tokenizer.decode([token_id]).replace("▁", " ").strip()
    prob = top_probs[i].item() * 100
    print(f"{i+1:<5} {token_text:<15} {prob:6.2f}%")

# ============================================
# STEP 5 — Also show the highest-probability next word
# ============================================
best_token_id = torch.argmax(probs).item()
best_word = tokenizer.decode([best_token_id]).replace("▁", " ").strip()
print("\nMost probable next word:", repr(best_word))

WE NED TO LOGIN TO HUGGING FACE
GENERATE NEW TOKEN HF_TOKEN
Copy that token code and come back to Google Colab and in the side bar there is KEY icon click on it and enter HF_TOKEN and next you paste the token code which is copied from hugging face
And run the code and change the prompt and see the probability
