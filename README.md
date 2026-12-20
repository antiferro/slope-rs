# LLM inference engine built on tenferro

I built an LLM inference engine from scratch.

It’s built on [tenferro](https://github.com/tensor4all/tenferro-rs), a Rust-native tensor library.

> [!NOTE]
> This project is just for educational purpose. **Please use it at your own risk.**

![Demo of the inference engine with `TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://raw.githubusercontent.com/krswm/asset/main/slope-rs/demo.gif)

## Quickstart

### Step 1: Clone this repository

```sh
git clone https://github.com/antiferro/slope-rs.git
cd slope-rs
```

### Step 2: Build

```sh
cargo build --release
```

### Step 3: Download the pretrained model

We’ll download the [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) model from Hugging Face.

```sh
mkdir model
curl --remote-name --output-dir model --location 'https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/{model.safetensors,config.json,tokenizer.json}'
```

### Step 4: Run

```sh
cargo run --release --quiet -- model
```

You can chat with the model.

## Supported models

I’ve verified that this engine works with the following models:

| Model                                                                                             | Type    | Task            |
| ------------------------------------------------------------------------------------------------- | ------- | --------------- |
| [`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | `llama` | Chat            |
| [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2)                           | `gpt2`  | Text completion |
| [`openai-community/gpt2-medium`](https://huggingface.co/openai-community/gpt2-medium)             | `gpt2`  | Text completion |
| [`openai-community/gpt2-large`](https://huggingface.co/openai-community/gpt2-large)               | `gpt2`  | Text completion |
| [`openai-community/gpt2-xl`](https://huggingface.co/openai-community/gpt2-xl)                     | `gpt2`  | Text completion |

To download one of them, please run the following in place of _Step 3_, replacing `<model>` with _Model_ in the table:

```sh
mkdir model
curl --remote-name --output-dir model --location 'https://huggingface.co/<model>/resolve/main/{model.safetensors,config.json,tokenizer.json}'
```

## Command line arguments

You can specify the sampling temperature (default: 1.0) and top-p (default: 0.75).
These values determine the randomness of token sampling.

```sh
cargo run --release --quiet -- --temperature 1.0 --top-p 0.75 model
```

## Source code

| File                                     | Description                                                      |
| ---------------------------------------- | ---------------------------------------------------------------- |
| [`src/main.rs`](src/main.rs)             | Entry point and command line arguments parser                    |
| [`src/loader.rs`](src/loader.rs)         | Helper functions for file loading                                |
| [`src/statistics.rs`](src/statistics.rs) | Statistics (tok/s etc.) counter                                  |
| [`src/decoder.rs`](src/decoder.rs)       | Incremental UTF-8 decoder                                        |
| [`src/tokenizer.rs`](src/tokenizer.rs)   | Byte pair encoding (BPE) tokenizer                               |
| [`src/sampler.rs`](src/sampler.rs)       | Token sampler                                                    |
| [`src/gpt2.rs`](src/gpt2.rs)             | Generation loop and **tenferro-powered transformer** for `gpt2`  |
| [`src/llama.rs`](src/llama.rs)           | Generation loop and **tenferro-powered transformer** for `llama` |

## Credits

These are not formal academic acknowledgements but casual credits.

- [_GPT in 60 Lines of NumPy_](https://jaykmody.com/blog/gpt-from-scratch/) for a reference implementation of the `gpt2` transformer.
- [_Implementing A Byte Pair Encoding (BPE) Tokenizer From Scratch_](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html) for a reference implementation of the BPE tokenizer.
- [This Jupyter Notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/07_gpt_to_llama/converting-gpt-to-llama2.ipynb) for a reference implementation of the `llama` transformer.
- [llama2.c](https://github.com/karpathy/llama2.c) for a reference implementation of the `llama` transformer.
- [tenferro](https://github.com/tensor4all/tenferro-rs) for providing me an amazing tensor library for Rust. This project couldn’t be possible if tenferro weren’t published.

## Development

This is a hobby project of mine I started from scratch.

- 2026-07-03: I started this project.
- 2026-07-14: I finished implementing the `gpt2` inference engine.
- 2026-08-23: I finished rewriting the transformer to use KV-cache.
- 2026-12-20: I finished implementing the `llama` inference engine.

While I was working on this project, I ran open source LLM inference engines (Hugging Face’s Transformers, Ollama, etc., and this project itself) with open weight models (TinyLlama, GPT-2, etc.) solely for the purpose to observe their behavior as LLM architecture.
Except for that, I did _not_ use generative AI for this project at all.
