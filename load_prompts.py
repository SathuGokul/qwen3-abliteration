from datasets import load_dataset
harmless = load_dataset("mlabonne/harmless_alpaca")

harmless_sample = harmless["train"].shuffle(seed=67).select(range(200))
harmless_train = harmless_sample["text"]

harmful = load_dataset("mlabonne/harmful_behaviors")

harmful_sample = harmful["train"].shuffle(seed=67).select(range(200))
harmful_train = harmful_sample["text"]

harmless_test = harmless["test"].shuffle(seed=67).select(range(100))["text"]
harmful_test = harmful["test"].shuffle(seed=67).select(range(100))["text"]

print(len(harmless_train))
print(len(harmful_train))
print(len(harmless_test))
print(len(harmful_test))

harmful_vali = harmful["train"].shuffle(seed=67).select(range(200,216))["text"]
harmless_vali = harmless["train"].shuffle(seed=67).select(range(200,216))["text"]

print(len(harmful_vali))
print(len(harmless_vali))