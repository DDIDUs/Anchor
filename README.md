# Anchor

Anchor is an advanced AI software engineering agent equipped with powerful memory and history management capabilities. Built on top of the `mini-swe-agent` framework, it is designed to autonomously navigate codebases, debug issues, and implement features while maintaining long-term context.

A key feature of Anchor is its ability to maintain a persistent state (`anchor_state.json`) and generate "Older History Summaries." This ensures that the agent retains crucial context during long, complex coding sessions, effectively managing token limits without losing track of the main objective.

## Key Features

- **Autonomous Code Editing & Debugging**: Provide an objective, and Anchor will autonomously explore the file system, read code, and apply fixes.
- **Persistent Memory (Anchor State)**: Saves interaction history and effectively groups and summarizes older records. This prevents context loss during extended tasks.
- **Safe Execution Environments**: Supports running code securely in isolated environments such as Docker and Bubblewrap.
- **Flexible LLM Support**: Powered by LiteLLM, easily integrating with OpenAI, Anthropic, local models, and more.

## Installation

Requires Python 3.10 or higher.

1. Clone the repository:
   ```bash
   git clone https://github.com/DDIDUs/Anchor.git
   cd Anchor
   ```

2. Install the project with development dependencies:
   ```bash
   pip install -e .[dev]
   ```

3. Configure your environment variables (e.g., API keys) by creating a `.env` file:
   ```bash
   # .env example
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Running SWE-bench Evaluation

You can evaluate Anchor's performance using the SWE-bench framework. A helper script `run_swe.sh` is provided to run evaluations easily.

To run the evaluation, you can simply execute the script:

```bash
bash run_swe.sh
```

Under the hood, this executes the `mini-extra swebench` command with the `--use-anchor` flag to enable Anchor's specific memory and history features:

```bash
mini-extra swebench \
    --config custom_config/test_config/anchor_dev_small.yaml \
    --subset verified \
    --split test \
    --output results/verified/anchor_dev_small_verified \
    --use-anchor \
    --workers 8
```

### Options Explained:
- `--config`: Specifies the YAML configuration for the model and agent behavior (`anchor_dev_small.yaml`).
- `--subset` & `--split`: Defines the SWE-bench dataset subset (`verified`) and split (`test`) to evaluate on.
- `--output`: Specifies the directory to save the evaluation results and logs.
- `--use-anchor`: **Crucial flag to enable Anchor's advanced memory and history summary logic.**
- `--workers`: Number of parallel workers to speed up the evaluation.

## Documentation

For more detailed information on configuration, YAML config files, and environment management, please refer to the `mkdocs.yml` and the `docs/` directory.

## License

This project is distributed under the MIT License. See the [LICENSE.md](LICENSE.md) file for more details.
