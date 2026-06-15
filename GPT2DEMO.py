from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
model_name = 'gpt2'

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()        # disable dropout — we're doing inference, not training
print("Loaded GPT-2")

prompt = "SaaS founders who automate customer support with AI"
input = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    output = model.generate(
        **input,
        max_new_tokens   = 60,
        do_sample        = True,
        temperature      = 0.8,
        top_k            = 50,
        top_p            = 0.95,
        repetition_penalty = 1.2,
        pad_token_id     = tokenizer.eos_token_id,
    )

generated_text = tokenizer.decode(
    output[0],
    skip_special_tokens=True
)

print(generated_text)

tokens = tokenizer(prompt, return_tensors="pt")
token_id = tokens["input_ids"][0]

with torch.no_grad():
    outputs = model(**tokens)

logits = outputs.logits  # shape: (1, seq_len, vocab_size)
print(f"Logits shape : {tuple(logits.shape)}")
print(f"  → batch=1, seq_len={logits.shape[1]}, vocab={logits.shape[2]:,}\n")

last_token_logits = logits[:, -1, :]

probs = torch.softmax(
    last_token_logits,
    dim=-1
)
top_probs, top_indices = torch.topk(
    probs,
    k=10
)
for prob, idx in zip(
    top_probs[0],
    top_indices[0]
):
    token = tokenizer.decode([idx])
    print(token, prob.item())



# | Feature            | BERT               | GPT                   |
# | ------------------ | ------------------ | --------------------- |
# | Architecture       | Encoder            | Decoder               |
# | Training Objective | Masked LM          | Next Token Prediction |
# | Bidirectional      | Yes                | No                    |
# | Text Generation    | Poor               | Excellent             |
# | Classification     | Excellent          | Okay                  |
# | Chatbots           | Poor               | Excellent             |
# | Embeddings         | Excellent          | Good                  |
# | Summarization      | Usually fine-tuned | Strong                |
