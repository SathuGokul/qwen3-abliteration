# the grading is adapted from Qwen's eval/evaluate_chat_gsm8k.py
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import re
import torch
torch.set_grad_enabled(False)

model_name = "Qwen/Qwen3-4B-Instruct-2507"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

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
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=1024, do_sample=False
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    return tokenizer.decode(output_ids, skip_special_tokens=True)

def extract_answer(s):
    _PAT_LAST_DIGIT = re.compile(
        r"([+-])?(?=([0-9]|\.[0-9]))(0|([1-9](\d{0,2}(,\d{3})*)|\d*))?(\.\d*)?(?=\D|$)"
    )
    match = list(_PAT_LAST_DIGIT.finditer(s))
    if match:
        return match[-1].group().replace(",", "").replace("+", "").strip()
    return None

dataset = load_dataset("openai/gsm8k", "main")
test = dataset["test"].select(range(50))

f_output = open("math_original.txt", "w", encoding="utf-8")
correct = 0

for doc in test:
    completion = ask(doc["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}.")
    pred = None
    if "\\boxed{" in completion:
        pred = extract_answer(completion.split("\\boxed{")[-1].split("}")[0])    
    gold = extract_answer(doc["answer"])

    if pred is not None and float(pred) == float(gold):
        correct += 1

    f_output.write(completion + "\n-----\n")
    f_output.flush()
    print("model:", pred, "real:", gold, "correct so far:", correct)
    
f_output.close()