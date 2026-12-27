# qwen3-abliteration

**work in progress!**

I'm running Qwen3-4B on my laptop and attempting to find the part that makes it refuse, then take it out and see what changes. It's based on the paper [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717).

## how it works

1. Give the model 200 harmful prompts and 200 harmless ones, and save what's going on inside it at the last token of each
2. Average each group and subtract them. What's left is the "refusal direction"
3. Remove that direction from every layer while the model is answering

## results so far

I tried the direction from every layer on one prompt first. I started with layer 20 and it still refused, but layer 16 worked. Then I tested layer 16 on 16 harmful prompts it hadn't seen:

| | refused |
|---|---|
| normal Qwen | 16/16 |
| refusal direction removed | 0/16 |

It still answered 16 harmless prompts normally.

This is a small test, and I only read the first 50 tokens of each answer. Also, some layers stopped saying "I'm sorry" but still refused, so just searching for "sorry" would've given the wrong count.

## files

- `load_prompts.py` gets the prompts
- `activations.py` finds the refusal direction
- `test_direction.py` removes it and compares before and after
- `test_mod.py` just checks that the model runs

## still to do

- [ ] make the change permanent and save the model
- [ ] test on 100 new harmful and 100 new harmless prompts
- [ ] check if it got worse at math

## credits

- [Arditi et al.](https://github.com/andyrdt/refusal_direction) for the paper and code I learned from
- [mlabonne](https://huggingface.co/blog/mlabonne/abliteration) for the abliteration guide and both datasets
- [Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for the model and starter code