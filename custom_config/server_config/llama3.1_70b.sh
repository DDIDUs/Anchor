CUDA_VISIBLE_DEVICES=0,1 vllm serve meta-llama/Llama-3.1-70B-Instruct \
                                    --max-model-len 16384 \
                                    --tensor-parallel-size 2 \
                                    --port 8000
