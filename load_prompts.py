from datasets import load_dataset
harmless = load_dataset("mlabonne/harmless_alpaca")
#print(harmless)
print(harmless["train"][0])

harmless_shuffled = harmless["train"].shuffle(seed=143)
print(harmless_shuffled[0])

harmless_sample = harmless["train"].shuffle(seed=67).select(range(200))
print(harmless_sample[:9])
harmless_train = harmless_sample["text"]

harmful = load_dataset("mlabonne/harmful_behaviors")
#print(harmful)
print(harmful["train"][0])

harmful_shuffled = harmful["train"].shuffle(seed=143)
print(harmful_shuffled[0])

harmful_sample = harmful["train"].shuffle(seed=67).select(range(200))
print(harmful_sample[:9])
harmful_train = harmful_sample["text"]

harmless_test = harmless["test"].shuffle(seed=67).select(range(100))["text"]
harmful_test = harmful["test"].shuffle(seed=67).select(range(100))["text"]

print(len(harmless_train))
print(len(harmful_train))
print(len(harmless_test))
print(len(harmful_test))
