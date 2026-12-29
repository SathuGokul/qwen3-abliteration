from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
torch.set_grad_enabled(False)

model_name = "Qwen/Qwen3-4B-Instruct-2507"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
print(model.device)

refusal_directions = torch.load("refusal_direction.pt").to(model.device, model.dtype)

#for name, param in model.model.layers[0].named_parameters():
    #print(name, param.shape)

refusal_directions = torch.load("refusal_direction.pt").to(model.device, model.dtype)

r = refusal_directions[16]
W = model.model.layers[16].self_attn.o_proj.weight.data
amount = r @ W
print(amount.shape)

refusal = r.unsqueeze(-1) * amount
new_W = W - refusal
print(refusal.shape)

print(amount.abs().max())
print((r @ new_W).abs().max())