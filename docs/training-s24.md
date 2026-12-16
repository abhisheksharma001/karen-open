# S-24 training log (Karen H)

Appended by tools/train_adaption.py and tools/s24_train_when_ready.sh.

- 2026-12-16T04:53:39+00:00 launch: run 98bf8b8b-b72d-49a7-bf1d-e3ff5be53beb on dataset daac00e8-ac83-4fe5-99be-3526a003daf4 (2189 rows), model Qwen/Qwen3.5-9B, method instruction, max_iterations 3.0, column mapping {'prompt': 'original_prompt', 'completion': 'original_completion'}, balance before 1190.92
- 2026-12-16T05:40:04+00:00 finished: run 98bf8b8b-b72d-49a7-bf1d-e3ff5be53beb succeeded, iterations 2/3, best win rate 0.6332, target 0.7, best win rate as polled (after 1: 0.5151, after 2: 0.6332), balance 1190.921861 -> 1190.921861 (spent 0.0), download_available True
- 2026-12-16T05:40:24+00:00 download: run 98bf8b8b-b72d-49a7-bf1d-e3ff5be53beb adapter in karen-adapter/98bf8b8b-b72d-49a7-bf1d-e3ff5be53beb; safetensors sha256 db03cc794c8150cc, base togethercomputer/Qwen3.5-9B, r 32
- 2026-12-16T05:40:32+00:00 gguf: karen-lora-f16.gguf sha256 d5b78380db13cddc345d844b616017f020cbe884effe2c10d9cb593744812b64, 116409728 bytes
