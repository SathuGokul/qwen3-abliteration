from transformers import AutoModelForCausalLM, AutoTokenizer
from load_prompts import harmless_train, harmful_train, harmful_vali, harmless_vali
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

refusal_directions = torch.load("refusal_direction.pt").to(model.device, model.dtype)
def remove_refusal_direction(module, args, output):
    x = output
    r = refusal_direction 
    dot_product =  (x @ r).unsqueeze(-1)
    refusal = dot_product * r
    res = x - refusal
    return res

for p in harmful_vali:
    print("before", ask(p))
    
for i in [16]:
    refusal_direction = refusal_directions[i]
    handles = []
    for layer in model.model.layers:
        handles.append(layer.register_forward_hook(remove_refusal_direction))

    #print("After")
   # print(ask(i, harmless_train[0]))
    print("harmful")
    for j in harmful_vali:
        print(i, ask(j))

    print("harmless")

    for j in harmless_vali:
        print(i, ask(j))

    for h in handles:
        h.remove()

