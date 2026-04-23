CUDA_VISIBLE_DEVICES=2,3 vllm serve openai/gpt-oss-120b \
    --tensor-parallel-size 2 \
    --async-scheduling \
    --tool-call-parser openai \
    --enable-auto-tool-choice \
    --port 8001