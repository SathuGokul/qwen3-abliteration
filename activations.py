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
print(harmless_train[0])

messages = [
    {"role": "user", "content": harmless_train[0]}  
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

outputs = model(**model_inputs, output_hidden_states=True)   
print(len(outputs.hidden_states))        
print(outputs.hidden_states[0].shape)    

layer = 20
pos = -1  # position index
last_token = outputs.hidden_states[layer][:, pos, :]
print(last_token.shape)

harmless_acts = []

for t in harmless_train[:8]:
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

    harmless_acts.append(last_token)
    
print(len(harmless_acts))