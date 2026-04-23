vllm serve mistralai/Devstral-2-123B-Instruct-2512 \
    --tool-call-parser mistral --enable-auto-tool-choice \
    --tensor-parallel-size 4 --async-scheduling