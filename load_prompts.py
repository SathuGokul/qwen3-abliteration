from datasets import load_dataset
harmless = load_dataset("mlabonne/harmless_alpaca")
#print(harmless)
print(harmless["train"][0])

harmless_shuffled = harmless["train"].shuffle(seed=143)
print(harmless_shuffled[0])

harmless_sample = harmless["train"].shuffle(seed=67).select(range(200))
print(harmless_sample[:9])

