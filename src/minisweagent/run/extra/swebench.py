#!/usr/bin/env python3

"""Run mini-SWE-agent on SWE-bench instances in batch mode."""
# Read this first: https://mini-swe-agent.com/latest/usage/swebench/  (usage docs)

import concurrent.futures
import json
import random
import re
import os
import subprocess
import threading
import time
import traceback
from pathlib import Path

import typer
import yaml
from datasets import load_dataset
from jinja2 import StrictUndefined, Template
from rich.live import Live

from minisweagent import Environment
from minisweagent.agents.anchor_builder import AnchorBuilder
from minisweagent.agents.default import DefaultAgent
from minisweagent.agents.runtime import Runtime
from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.environments import get_environment
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models import get_model
from minisweagent.run.extra.utils.batch_progress import RunBatchProgressManager
from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import add_file_handler, logger

_HELP_TEXT = """Run mini-SWE-agent on SWEBench instances.

[not dim]
More information about the usage: [bold green]https://mini-swe-agent.com/latest/usage/swebench/[/bold green]
[/not dim]
"""

app = typer.Typer(rich_markup_mode="rich", add_completion=False)

DATASET_MAPPING = {
    "full": "princeton-nlp/SWE-Bench",
    "verified": "princeton-nlp/SWE-Bench_Verified",
    "lite": "princeton-nlp/SWE-Bench_Lite",
    "multimodal": "princeton-nlp/SWE-Bench_Multimodal",
    "multilingual": "swe-bench/SWE-Bench_Multilingual",
    "smith": "SWE-bench/SWE-smith",
    "_test": "klieret/swe-bench-dummy-test-dataset",
    "pro": "ScaleAI/SWE-bench_Pro",
}


_OUTPUT_FILE_LOCK = threading.Lock()


class ProgressTrackingAgent(DefaultAgent):
    """Simple wrapper around DefaultAgent that provides progress updates."""

    def __init__(self, *args, progress_manager: RunBatchProgressManager, instance_id: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self.progress_manager: RunBatchProgressManager = progress_manager
        self.instance_id = instance_id

    def step(self) -> dict:
        """Override step to provide progress updates."""
        self.progress_manager.update_instance_status(
            self.instance_id, f"Step {self.model.n_calls + 1:3d} (${self.model.cost:.2f})"
        )
        return super().step()


def get_swebench_docker_image_name(instance: dict) -> str:
    """Get the image name for a SWEBench instance."""
    is_pro = instance.get("requirements", None)
    if is_pro is not None:
        if "dockerhub_tag" in instance:
            return f"jefzda/sweap-images:{instance['dockerhub_tag']}"

        if (repo := instance.get("repo")) and "__" in instance["instance_id"]:
            # Logic for SWE-bench Pro
            # format: jefzda/sweap-images:{repo_base}.{repo_name}-{repo_base}__{repo_name}-{hash}
            # example: jefzda/sweap-images:gravitational.teleport-gravitational__teleport-82185f232ae8974258397e121b3bc2ed0c3729ed-v626ec2a48416b10a88641359a169d99e935ff03
            
            repo_parts = repo.split("/")
            if len(repo_parts) == 2:
                repo_base, repo_name = repo_parts
                repo_slug = f"{repo_base}__{repo_name}"
                
                # Extract hash from instance_id
                # instance_id format: instance_{repo_slug}-{hash} or {repo_slug}-{hash}
                
                # Pattern to capture everything after "{repo_slug}-"
                match = re.search(f"{re.escape(repo_slug)}-(.+)", instance["instance_id"])
                if match:
                    hash_suffix = match.group(1)
                    image_tag = f"{repo_base}.{repo_name}-{repo_slug}-{hash_suffix}"
                    # Docker tag limit is 128 characters
                    if len(image_tag) > 128:
                        # Truncate the hash_suffix to fit
                        # We need to keep the structure valid, so we'll truncate the hash part
                        # hash_suffix is usually hash1-vhash2
                        # Let's try to shorten hash1
                        max_len = 128 - len(f"{repo_base}.{repo_name}-{repo_slug}-")
                        if max_len > 10:
                            hash_suffix = hash_suffix[:max_len]
                    # Do NOT lower() the whole string, as repo_slug might be case-sensitive (e.g. NodeBB__NodeBB)
                    # repo_base and repo_name in the prefix are seemingly always lowercase in the registry
                    # So we explicitly lower them for the prefix part.
                    image_tag = f"{repo_base.lower()}.{repo_name.lower()}-{repo_slug}-{hash_suffix}"
                    image_name = f"jefzda/sweap-images:{image_tag}"
                    return image_name
    else:
        image_name = instance.get("image_name", None)
        if image_name is None:
            # Docker doesn't allow double underscore, so we replace them with a magic token
            iid = instance["instance_id"]
            id_docker_compatible = iid.replace("__", "_1776_")
            image_name = f"docker.io/swebench/sweb.eval.x86_64.{id_docker_compatible}:latest".lower()
        return image_name


class ProDockerEnvironment(DockerEnvironment):
    """Docker environment that avoids invoking bash as a login shell."""

    def _start_container(self):
        """Start the Docker container and return the container ID."""
        # Force entrypoint reset to ensure 'sleep' command works even if image has strict entrypoint
        if "--entrypoint" not in self.config.run_args:
            self.config.run_args.extend(["--entrypoint", ""])
            
        try:
            super()._start_container()
        except subprocess.CalledProcessError as e:
            # Check for "image not found" related errors (125: docker run error, 127: command not found)
            # 125 is the most common for "Unable to find image"
            if e.returncode in [125, 127]:
                logger.warning(f"Failed to start container with image {self.config.image}. Trying alternatives...")
                
                # Dynamic Image Resolution Strategy
                # 1. Strip -vnan if present
                # 2. ElementHQ fix: replace "element-web" in prefix with "element"
                
                original_image = self.config.image
                candidates = []
                
                # Strategy 1: Strip -vnan from the tag
                if original_image.endswith("-vnan"):
                    candidates.append(original_image[:-5])
                
                # Strategy 2: ElementHQ prefix fix
                # "element-hq.element-web-..." -> "element-hq.element-..."
                if "element-hq.element-web-" in original_image:
                    candidates.append(original_image.replace("element-hq.element-web-", "element-hq.element-"))
                    # Also try combined: ElementHQ fix + strip -vnan
                    if original_image.endswith("-vnan"):
                         candidates.append(original_image.replace("element-hq.element-web-", "element-hq.element-")[:-5])

                # Iterate and try candidates
                for candidate in candidates:
                    logger.info(f"Checking existence of alternative image: {candidate}")
                    try:
                        # Check if image exists (remote registry or local)
                        # We use manifest inspect for remote check, which is lightweight
                        subprocess.run(
                            ["docker", "manifest", "inspect", candidate], 
                            check=True, 
                            stdout=subprocess.DEVNULL, 
                            stderr=subprocess.DEVNULL
                        )
                        logger.info(f"Found valid alternative image: {candidate}. Retrying...")
                        self.config.image = candidate
                        self.image_name = candidate # Update the instance variable too if needed by parent
                        
                        # Recursive retry with the new image
                        # But since we are modifying self.config.image, we can just call super()._start_container() again?
                        # No, super() might have failed partway. Safer to call recursively or loop?
                        # A recursive call to _start_container is tricky if we don't reset state.
                        # But _start_container in parent is simple enough.
                        super()._start_container()
                        return # Success!
                    except subprocess.CalledProcessError:
                        logger.debug(f"Candidate {candidate} not found.")
                        continue
                
                # If we exhausted candidates and still failed, re-raise the original error (or a new one)
                logger.error(f"All alternative images failed for {original_image}.")
                
            if e.returncode == 130:
                logger.error(
                    "Container start failed with exit code 130 (SIGINT). "
                    "This usually means the process was interrupted, often due to a timeout during image pull. "
                    "Try increasing 'pull_timeout' in config or pull the image manually."
                )
            raise

    def execute(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict[str, str]:
        """Execute a command in the Docker container and return the result as a dict."""
        cwd = cwd or self.config.cwd
        assert self.container_id, "Container not started"

        cmd = [self.config.executable, "exec", "-w", cwd]
        for key in self.config.forward_env:
            if (value := os.getenv(key)) is not None:
                cmd.extend(["-e", f"{key}={value}"])
        for key, value in self.config.env.items():
            cmd.extend(["-e", f"{key}={value}"])
        
        # Use simple bash -c to avoid invoking login shell and potentially conflicting profile scripts
        cmd.extend([self.container_id, "bash", "-c", command])

        result = subprocess.run(
            cmd,
            text=True,
            timeout=timeout or self.config.timeout,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if result.returncode != 0 and "No such container" in result.stdout:
            # Debugging: check container status
            logger.error(f"Container {self.container_id} seems to have died. Checking status...")
            try:
                subprocess.run(["docker", "ps", "-a", "-f", f"id={self.container_id}"], check=False)
                subprocess.run(["docker", "logs", self.container_id], check=False)
            except Exception:
                pass
        
        return {"output": result.stdout, "returncode": result.returncode}


def get_sb_environment(config: dict, instance: dict) -> Environment:
    env_config = config.setdefault("environment", {})
    env_config["environment_class"] = env_config.get("environment_class", "docker")
    image_name = get_swebench_docker_image_name(instance)
    if env_config["environment_class"] == "docker":
        env_config["image"] = image_name
    elif env_config["environment_class"] == "singularity":
        env_config["image"] = "docker://" + image_name
    
    if config.get("_is_pro") and env_config["environment_class"] == "docker":
        # Use ProDockerEnvironment for SWE-bench Pro to avoid login shell issues
        env = ProDockerEnvironment(**env_config)
    else:
        env = get_environment(env_config)

    if startup_command := config.get("run", {}).get("env_startup_command"):
        startup_command = Template(startup_command, undefined=StrictUndefined).render(**instance)
        out = env.execute(startup_command)
        if out["returncode"] != 0:
            raise RuntimeError(f"Error executing startup command: {out}")
    return env


def update_preds_file(output_path: Path, instance_id: str, model_name: str, result: str):
    """Update the output JSON file with results from a single instance."""
    with _OUTPUT_FILE_LOCK:
        output_data = {}
        if output_path.exists():
            output_data = json.loads(output_path.read_text())
        output_data[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": result,
        }
        output_path.write_text(json.dumps(output_data, indent=2))


def remove_from_preds_file(output_path: Path, instance_id: str):
    """Remove an instance from the predictions file."""
    if not output_path.exists():
        return
    with _OUTPUT_FILE_LOCK:
        output_data = json.loads(output_path.read_text())
        if instance_id in output_data:
            del output_data[instance_id]
            output_path.write_text(json.dumps(output_data, indent=2))


def process_instance(
    instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
) -> None:
    """Process a single SWEBench instance."""
    instance_id = instance["instance_id"]
    instance_dir = output_dir / instance_id
    # avoid inconsistent state if something here fails and there's leftover previous files
    remove_from_preds_file(output_dir / "preds.json", instance_id)
    (instance_dir / f"{instance_id}.traj.json").unlink(missing_ok=True)
    model = get_model(config=config.get("model", {}))
    task = instance["problem_statement"]

    progress_manager.on_instance_start(instance_id)
    progress_manager.update_instance_status(instance_id, "Pulling/starting docker")

    agent = None
    extra_info = None

    try:
        env = get_sb_environment(config, instance)
        
        # Probe for git repository and update CWD
        # Some SWE-bench Pro instances (e.g. teleport) might not have repo in /testbed
        for candidate in ["/testbed", "/app", "/"]:
            # Check if .git exists in candidate dir
            res = env.execute(f"test -d {candidate}/.git")
            if res["returncode"] == 0:
                if env.config.cwd != candidate:
                    logger.info(f"Detected git repository at {candidate}. Updating CWD from {env.config.cwd}.")
                    env.config.cwd = candidate
                break
        
        if config.get("use_anchor"):
            top_k_history = config.get("top_k_history", 3)
            anchor_builder = AnchorBuilder(model, top_k_history=top_k_history)
            anchor_state_path = instance_dir / "anchor_state.json"
            env = Runtime(env, anchor_builder, anchor_state_path=anchor_state_path)
            env.init_state(instance["problem_statement"])
            
        agent = ProgressTrackingAgent(
            model,
            env,
            progress_manager=progress_manager,
            instance_id=instance_id,
            **config.get("agent", {}),
        )
        exit_status, result = agent.run(task)
    except Exception as e:
        logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
        exit_status, result = type(e).__name__, str(e)
        extra_info = {"traceback": traceback.format_exc()}
    finally:
        save_traj(
            agent,
            instance_dir / f"{instance_id}.traj.json",
            exit_status=exit_status,
            result=result,
            extra_info=extra_info,
            instance_id=instance_id,
            print_fct=logger.info,
        )
        update_preds_file(output_dir / "preds.json", instance_id, model.config.model_name, result)
        progress_manager.on_instance_end(instance_id, exit_status)


def filter_instances(
    instances: list[dict], *, filter_spec: str, slice_spec: str = "", shuffle: bool = False
) -> list[dict]:
    """Filter and slice a list of SWEBench instances."""
    if shuffle:
        instances = sorted(instances.copy(), key=lambda x: x["instance_id"])
        random.seed(42)
        random.shuffle(instances)
    before_filter = len(instances)
    instances = [instance for instance in instances if re.match(filter_spec, instance["instance_id"])]
    if (after_filter := len(instances)) != before_filter:
        logger.info(f"Instance filter: {before_filter} -> {after_filter} instances")
    if slice_spec:
        values = [int(x) if x else None for x in slice_spec.split(":")]
        instances = instances[slice(*values)]
        if (after_slice := len(instances)) != before_filter:
            logger.info(f"Instance slice: {before_filter} -> {after_slice} instances")
    return instances


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    subset: str = typer.Option("lite", "--subset", help="SWEBench subset to use or path to a dataset", rich_help_panel="Data selection"),
    split: str = typer.Option("dev", "--split", help="Dataset split", rich_help_panel="Data selection"),
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "-c", "--model-class", help="Model class to use (e.g., 'anthropic' or 'minisweagent.models.anthropic.AnthropicModel')", rich_help_panel="Advanced"),
    redo_existing: bool = typer.Option(False, "--redo-existing", help="Redo existing instances", rich_help_panel="Data selection"),
    config_spec: Path = typer.Option( builtin_config_dir / "extra" / "swebench.yaml", "-c", "--config", help="Path to a config file", rich_help_panel="Basic"),
    environment_class: str | None = typer.Option( None, "--environment-class", help="Environment type to use. Recommended are docker or singularity", rich_help_panel="Advanced"),
    use_anchor: bool = typer.Option(False, "--use-anchor", help="Enable Anchor/Runtime debugging", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to {output_path}")
    add_file_handler(output_path / "minisweagent.log")

    dataset_path = DATASET_MAPPING.get(subset, subset)
    logger.info(f"Loading dataset {dataset_path}, split {split}...")
    instances = list(load_dataset(dataset_path, split=split))

    instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)
    if not redo_existing and (output_path / "preds.json").exists():
        existing_instances = list(json.loads((output_path / "preds.json").read_text()).keys())
        logger.info(f"Skipping {len(existing_instances)} existing instances")
        instances = [instance for instance in instances if instance["instance_id"] not in existing_instances]
    logger.info(f"Running on {len(instances)} instances...")

    config_path = get_config_path(config_spec)
    logger.info(f"Loading agent config from '{config_path}'")
    config = yaml.safe_load(config_path.read_text())
    if environment_class is not None:
        config.setdefault("environment", {})["environment_class"] = environment_class
    if model is not None:
        config.setdefault("model", {})["model_name"] = model
    if model_class is not None:
        config.setdefault("model", {})["model_class"] = model_class
    if use_anchor:
        config["use_anchor"] = True
    
    # Identify if we are running SWE-bench Pro
    config["_is_pro"] = (dataset_path == "ScaleAI/SWE-bench_Pro")

    progress_manager = RunBatchProgressManager(len(instances), output_path / f"exit_statuses_{time.time()}.yaml")

    def process_futures(futures: dict[concurrent.futures.Future, str]):
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in future for instance {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    with Live(progress_manager.render_group, refresh_per_second=4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(process_instance, instance, output_path, config, progress_manager): instance[
                    "instance_id"
                ]
                for instance in instances
            }
            try:
                process_futures(futures)
            except KeyboardInterrupt:
                logger.info("Cancelling all pending jobs. Press ^C again to exit immediately.")
                for future in futures:
                    if not future.running() and not future.done():
                        future.cancel()
                process_futures(futures)


if __name__ == "__main__":
    app()
