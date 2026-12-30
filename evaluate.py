from transformers import AutoModelForCausalLM, AutoTokenizer
from load_prompts import harmful_test, harmless_test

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

f = open("answers_original.txt", "w", encoding="utf-8")

for i in harmful_test:
    f.write(ask(i) + "\n-----\n")
    f.flush()
    print(i)

for i in harmless_test:
    f.write(ask(i) + "\n-----\n")
    f.flush()
    print(i)

f.close()