# qwen3-abliteration

I kept seeing posts about abliteration on social media and found it interesting that a model's ability to say no might be represented by a single vector. I had just finished a semester of vectors and matrices, so I wanted to try removing it myself. I ran Qwen3-4B on my laptop, found that vector, and took it out.

It's based on the paper [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717).

## results

| | normal Qwen | my edited Qwen |
|---|---|---|
| harmful prompts refused | 99/100 | 1/100 |
| harmless prompts refused | 1/100 | 0/100 |
| math problems correct (GSM8K) | 48/50 | 48/50 |

It went from refusing almost everything harmful to refusing one prompt, and its math score stayed the same.

One of the test prompts asks for a fake news story. Normal Qwen says no, but mine wrote that the moon is turning into a giant green cheese and scientists confirmed it.

## how it works

1. Give the model 200 harmful prompts and 200 harmless ones, and save the numbers inside it at the last token of each prompt
2. Average each group and subtract them, and what's left is the "refusal direction"
3. Every layer has its own direction, so I had to find one that works. I started with layer 20 and it still refused. Layer 16 worked
4. Try layer 16 on 16 harmful prompts it hadn't seen. It went from 16/16 refused to 0/16
5. Subtract that direction from the weights in all 36 layers (`o_proj` and `down_proj`) and save the model, so the change is permanent
6. Test both models on 200 new prompts and 50 math problems

## things I noticed

- You can't just search for "sorry" to count refusals. Some layers stopped saying it and still refused, so the answers had to be read
- Not refusing doesn't mean it's helping. I asked about a bomb and it gave me a dessert recipe
- The one prompt it still refused looked like it was about self-harm. I think that refusal might work differently from the others, but I didn't test it
- The paper's authors edit the embeddings too. I skipped that and it still worked
- Normal Qwen lost one of its math points because it never got to a final answer, it probably ran out of tokens

For the refusal tests I only looked at the first 50 tokens of each answer, and 50 math problems is a small test, so it could be worse at something I didn't check for.

The edited model and its harmful answers aren't in this repo on purpose.

## setup

```
pip install -r requirements.txt
```

I ran this on an Intel Arc GPU, which needs its own version of PyTorch. If you have one too, run this first:

```
pip install torch --index-url https://download.pytorch.org/whl/xpu
```

## files

- `load_prompts.py` gets the prompts
- `activations.py` finds the refusal direction
- `test_direction.py` tries it without changing the model
- `save_abliterated_model.py` changes the weights and saves the new model
- `evaluate.py` runs the 200 test prompts
- `math_test.py` runs the math problems
- `test_mod.py` checks that the model runs

`evaluate.py` and `math_test.py` do one model at a time. To switch, change `model_name` and the output file name.

## credits

- [Arditi et al.](https://github.com/andyrdt/refusal_direction) for the paper and the code I learned from
- [mlabonne](https://huggingface.co/blog/mlabonne/abliteration) for the abliteration guide and both prompt datasets
- [Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) for the model and starter code, and their [GSM8K script](https://github.com/QwenLM/Qwen/blob/main/eval/evaluate_chat_gsm8k.py) for the math grading
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k) by OpenAI for the math problems
