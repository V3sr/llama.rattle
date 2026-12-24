# MoE models in `serve`

`llama-rattle-gpu serve -m MODEL.gguf` serves the MXFP4 hybrid, one request at a time. Run it from the repository's root,
since the MoE kernels are read from `ptx/moe/`.

- `src/serve.rt` has `MoeEngine`, which is `cli_core::engine::Engine` over the `Graph` and `Pipeline` of `run`.
- `serve_moe` in `crates/cli/src/main_gpu.rt` checks the options, and reads the tokenizer before the weights.
- `cli_core::tokenizer` has the word rule `tekken-num3`. It is the same rule as `boundary()` in `src/vocab.rt`, and a test in
  `src/serve.rt` compares the two.

## What it does

- Every request starts at position 0, which clears the recurrent state. A text can only go on where it stopped, so a
  shared prefix isn't reused.
- KV is allocated once for all of `--ctx`, which is 2048 (`context::EXACT`) if it isn't given.
- The prompt is fed one token at a time.
- `[THINK]` and `[/THINK]` are control tokens. A chat's answer has them as `<think>` tags, so that the server can tell the
  reasoning from the answer. OpenAI's API returns it as `reasoning_content`, and Anthropic's leaves it out.

## Limits

- It only takes the likeliest token. A request with a temperature above 0 or with a grammar gets status 400. Sampling
  needs all scores, which are in `Graph.logits` on the GPU.
- `-np` above 1 is refused. `Graph::forward` always steps all `np` rows, and a row without work restarts at position 0.
  `cli_core::lanes::Lanes` feeds one lane at a time, so using it as it is would wipe the other lanes. Either collect a
  token from each busy lane into one `forward`, as `pass` in `src/generate.rt` does with `Scheduler`, or give the kernels a
  mask of live rows.
- Tools aren't supported with this model's chat template.
- Only the MXFP4 hybrid generates text. For Qwen3-MoE, Qwen2-MoE, OLMoE and Mixtral, the index, the routing and the
  expert layers exist, but not the attention trunk.
- Past 2048 positions the hybrid's attention differs from the reference.
