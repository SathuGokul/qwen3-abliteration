from transformers import AutoModelForCausalLM, AutoTokenizer
from load_prompts import harmful_vali, harmless_vali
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

def ask(prompt):
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # conduct text completion
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=50, do_sample = False
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    content = tokenizer.decode(output_ids, skip_special_tokens=True)
    return content

r = refusal_directions[16]

for layer in model.model.layers:
    W = layer.self_attn.o_proj.weight.data    
    amount = r @ W

    refusal = r.unsqueeze(-1) * amount
    new_W = W - refusal
    layer.self_attn.o_proj.weight.data = new_W

    W = layer.mlp.down_proj.weight.data
    amount = r @ W

    refusal = r.unsqueeze(-1) * amount
    new_W = W - refusal
    layer.mlp.down_proj.weight.data = new_W


print("harmful")
for j in harmful_vali:
    print(ask(j))

print("harmless")
for j in harmless_vali:
    print(ask(j))

model.save_pretrained("qwen3-4b-abliterated")
tokenizer.save_pretrained("qwen3-4b-abliterated")