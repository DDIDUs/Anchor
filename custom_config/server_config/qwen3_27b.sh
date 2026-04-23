CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3.5-27B --port 8005 --tensor-parallel-size 1 --max-model-len 262144 --reasoning-parser qwen3 --language-model-only --port 8004
