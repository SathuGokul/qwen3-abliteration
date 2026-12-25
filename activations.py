from transformers import AutoModelForCausalLM, AutoTokenizer
from load_prompts import harmless_train, harmful_train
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

layer = 20
pos = -1  # position index

def get_last_token_activation(prompts):
    acts = []
    for t in prompts:
        messages = [
            {"role": "user", "content": t}  
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        outputs = model(**model_inputs, output_hidden_states=True)   
    
        last_token = outputs.hidden_states[layer][:, pos, :]

        acts.append(last_token)

    #print(len(harmless_acts))
    return acts

harmless_acts = get_last_token_activation(harmless_train[:8])
harmful_acts = get_last_token_activation(harmful_train[:8])

print(len(harmless_acts))
print(len(harmful_acts))

print(harmless_acts[0])
print(harmful_acts[0])