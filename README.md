## My Note

News! tenferro v0.8.0 is released!
Big changes for me are: NN operation support by tenferro side!
https://docs.rs/tenferro-runtime/latest/tenferro_runtime/trait.TensorSessionOpsExt.html

- `sigmoid`
- silu! (useful for me, in llama2 and stable diffusion)
- softplus
- gelu! (useful for me, in gpt2 and stable diffusion)
  gelu_tanh uses the same formula that I've used (the tanh approximated one)
  plain `gelu`: I'm afraid of a slight slowdown by calculation of error function (?) (for ML I think highly accuracy is not needed;
  maybe for some purposes the exact GeLU is useful) I'll stick with gelu_tanh in my projects
- reduce_mean
- softmax! (useful for me, everywhere)
- log_softmax and masked_softamx, masked_log_softmax
- layer_norm! (useful for me in gpt2 and stable diffusion)
- rns_norm! (uselful for me in llama2)
- `take_along_axis`! (it can be useful in token embedding!)

Also!:

- (Dtype) convert and cast
- erf
- compare
- gather (what is this?)
- scatter (?)
- slice and `dynamic_slice`, `dynamic_update_slice`
- pad
- concatenate (may be useful for kv cacheing!)
- reverse
- `reduce_max` and `reduce_min`, `reduce_prod`, `reduce_sum_squares` (it might be good for softmax implementation from scratch but tenferro v0.8.0 already ships with softmax)
- tril and triu (not useful for me just now since I'm using kv cache in my implementations instead of masked self attention, it might be useful for CLIP inference tho)
- `extract_diag`, `embed_diag`
- BF16 is "proof" (?)

Ok Then, from now:
I'll use these pre-defined nn operators in my Rust inference engine projects.
I'll implement nn operations from scratch in Julia
so that I won't miss how nn operations, which are usually pre-defined by ml packages, work.

# GPT-2 Inference with tenferro

I built a GPT-2 inference engine from scratch in Rust.

It is built on [tenferro](https://github.com/tensor4all/tenferro-rs), a Rust-native tensor library.

![(Cherrypicked) demo](https://raw.githubusercontent.com/krswm/asset/main/slope-rs/demo.gif)

I also built:

- [An inference engine for GPT-2 in Julia](https://github.com/krswm/slope-jl)
- [An inference engine for Stable Diffusion in Rust](https://github.com/krswm/diff-rs)
- [An inference engine for Stable Diffusion in Julia](https://github.com/krswm/diff-jl)

## Quickstart

I made this project just for **educational purpose**. Use at your own risk.

It is assumed that you have cURL, Git, and Cargo installed on your machine.

**Download a pretrained GPT-2 model from Hugging Face.**

```
curl --progress-bar --location --remote-name --output-dir model --create-dirs 'https://huggingface.co/openai-community/gpt2/resolve/main/{config.json,vocab.json,merges.txt,model.safetensors}'
```

**Clone this repository.**

```
git clone https://github.com/krswm/slope-rs.git
cd slope-rs
```

**Compile the program.**

```
cargo build --release
```

**Start generating text.**
The GPT-2 model is not for chat conversation, but for text continuation.

```
target/release/slope-rs ../model 0.75 'Rust is a programming language. It is fun to code in Rust.'
```

The second parameter (`0.75` here) is sampling temperature, which controls the randomness of the generated text.
Set it to `0.0` to make the generated text deterministic.
Increase it to make the generated text more *creative*.

## Supported Models

This program only supports models that are build on the GPT-2 architecture.

This program only supports models that have the following files in the model repository.

- `config.json`
- `vocab.json`
- `merges.txt`
- `model.safetensors`

I have verified that this program works with the following models.

- [GPT-2](https://huggingface.co/openai-community/gpt2)
- [GPT-2 Medium](https://huggingface.co/openai-community/gpt2-medium)
- [GPT-2 Large](https://huggingface.co/openai-community/gpt2-large)
- [GPT-2 XL](https://huggingface.co/openai-community/gpt2-xl)

## Source Files

- [`src/loader.rs`](src/loader.rs) loads a file in [the Safetensors format](https://github.com/safetensors/safetensors) and converts the tensors into tenferro’s `TypedTensor`s.
- [`src/model.rs`](src/model.rs) builds a `struct` holding the parameters of the model.
- [`src/tokenizer.rs`](src/tokenizer.rs) converts your prompt into numbers that the model understands (tokens) with the BPE algorithm.
- [`src/transformer.rs`](src/transformer.rs) is the heart of the GPT-2 inferenece. It receives tokens (your prompt + already generated text) and predicts the next token.
- [`src/main.rs`](src/main.rs) loads files from the GPT-2 repository and generates text.

## My Future Plans

- Use GPU backend. tenferro provides CUDA and WebGPU backend. (I’m not sure whether I currently have an access for such hardware though…)
- Support variety of LLM architectures beyond GPT-2 such as Llama 2.
- Ultimately, implement LLM training from scratch. (I’m interested on [TinyStories](https://arxiv.org/pdf/2305.07759).)

## Credits

- [GPT-2](https://huggingface.co/openai-community/gpt2) for devising an influental LLM architecture.
- [*GPT in 60 Lines of NumPy*](https://jaykmody.com/blog/gpt-from-scratch/) (a blog post) for teaching me how to implement a GPT-2 inference engine from scratch.
- [*Implementing A Byte Pair Encoding (BPE) Tokenizer From Scratch*](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) (a blog post) for teaching me how to implement a BPE tokenizer from scratch.
- [tenferro](https://github.com/tensor4all/tenferro-rs) for providing me an amazing tensor library for Rust.

## Development

This is a hobby project of mine I started from scratch.

- 2026-07-03: I started this project.
- 2026-07-14: I finished implementing an GPT-2 inference engine in Rust.
- 2026-08-23: I finished rewriting the transformer to use KV-cache.

I used open source LLM inference engines (Ollama, etc.) and open weight LLM models (TinyLlama, GPT-2, etc.) only for the purpose to observe their behavior as LLM architecture.
Except for this, I did **not** use generative AI for this project at all.
