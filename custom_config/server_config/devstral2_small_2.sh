CUDA_VISIBLE_DEVICES=1 vllm serve mistralai/Devstral-Small-2-24B-Instruct-2512 \
    --tool-call-parser mistral --enable-auto-tool-choice --max-model-len 100000 \
    --tensor-parallel-size 1 --async-scheduling --port 8001