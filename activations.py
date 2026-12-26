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

        layers_of_acts = []
        for l in range(len(outputs.hidden_states)):
            layers_of_acts.append(outputs.hidden_states[l][:, pos, :])

        last_token = torch.cat(layers_of_acts, dim=0)

        acts.append(last_token)

    #print(len(harmless_acts))
    return acts

harmless_acts = get_last_token_activation(harmless_train)
harmful_acts = get_last_token_activation(harmful_train)
print(len(harmless_acts))
print(len(harmful_acts))

print(harmless_acts[0])
print(harmful_acts[0])

harmful_table = torch.stack(harmful_acts, dim=0)
harmless_table = torch.stack(harmless_acts, dim=0)
print(harmful_table.shape)
print(harmless_table.shape) 

harmful_mean_act = harmful_table.float().mean(dim=0)
harmless_mean_act = harmless_table.float().mean(dim=0)
print(harmful_mean_act)
print(harmless_mean_act)

refusal_direction= harmful_mean_act - harmless_mean_act
length = (refusal_direction**2).sum(dim=1,keepdim=True).sqrt()
refusal_direction = refusal_direction / length

print(harmful_table.shape)
print(refusal_direction.shape)
print(refusal_direction.norm(dim=1))

torch.save(refusal_direction, "refusal_direction.pt")