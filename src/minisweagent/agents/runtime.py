import json
import logging
from typing import Any

from minisweagent import Environment

try:
    from minisweagent.agents.anchor_builder import AnchorBuilder
except ImportError:
    # Handle potentially different import paths during dev vs install
    from .anchor_builder import AnchorBuilder

logger = logging.getLogger(__name__)

from pathlib import Path

class Runtime:
    def __init__(self, env: Environment, anchor_builder: AnchorBuilder, anchor_state_path: Path | str | None = None):
        """
        Runtime wrapper that intercepts commands to manage debugging state.
        
        Args:
            env_: The underlying environment (Docker, Local, etc.)
            anchor_builder: The initialized AnchorBuilder instance.
            anchor_state_path: Optional path to persist the anchor state JSON.
        """
        self.env = env
        self.anchor_builder = anchor_builder
        self.anchor_state_path = Path(anchor_state_path) if anchor_state_path else None
        self.anchor_state = {
            "target_context": "", # Should be initialized with task if possible
            "evidence": [],
            "debug_trace": [],
            "root_cause": "",
            "reasoning_trace": []
        }

    def init_state(self, task: str):
        """Initialize the state with the task description."""
        self.anchor_state["target_context"] = task
        self._save_anchor_state()

    def _save_anchor_state(self):
        """Persist the current anchor_state to disk if path is configured."""
        if self.anchor_state_path:
            try:
                # Ensure directory exists
                self.anchor_state_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.anchor_state_path, "w") as f:
                    json.dump(self.anchor_state, f, indent=2)
            except Exception as e:
                logger.error(f"Failed to save anchor state to {self.anchor_state_path}: {e}")

    def execute(self, command: str, **kwargs) -> dict[str, Any]:
        """
        Intercepts execution.
        If command is "echo READ_ANCHOR", checks state.
        Otherwise executes and updates state.
        """
        stripped_cmd = command.strip()
        
        if stripped_cmd == "echo READ_ANCHOR":
            # Render state using recent trace as context
            context_text = "\n".join(self.anchor_state.get("debug_trace", []))
            rendered_state = self._render_anchor_state(context_text)
            return {"output": rendered_state, "returncode": 0}
        
        # Parse command to extract thought and actual bash command
        thought, bash_command = self._parse_command(command)
        
        # Execute in real environment
        result = self.env.execute(bash_command, **kwargs)
        
        # Update state via AnchorBuilder
        # Note: result usually contains "output" and "returncode"
        output_str = result.get("output", "")
        
        try:
            updates = self.anchor_builder.update_state(self.anchor_state, bash_command, output_str, thought=thought)
            self.anchor_builder.apply_updates(self.anchor_state, updates)
            self._save_anchor_state()
        except Exception as e:
            logger.error(f"Failed to update anchor state: {e}")
            
        # --- [Auto-Inject Logic] ---
        # If the expected trigger command failed, auto-inject the patch history so the agent
        # does not forget to review past failures.
        if result.get("returncode", 0) != 0 and self.anchor_builder._is_trigger_command(bash_command):
            if self.anchor_state.get("patch_history"):
                context_text = f"Command: {bash_command}\nOutput: {output_str}"
                anchor_report = self._render_anchor_state(context_text)
                injected_notice = (
                    f"\n\n{'='*20} SYSTEM AUTO-INTERCEPT {'='*20}\n"
                    f"Command failed with an error. Auto-displaying Anchor History to prevent repeating mistakes:\n\n"
                    f"{anchor_report}"
                )
                result["output"] = output_str + injected_notice
        # -----------------------------
        
        return result

    def _parse_command(self, command: str) -> tuple[str, str]:
        """
        Parses the input command string to extract 'THOUGHT' and the actual bash code block.
        
        Expected format:
        THOUGHT: <Reasoning text>
        
        ```bash
        <actual command>
        ```
        
        Returns:
            thought (str): The reasoning text.
            bash_command (str): The executable command.
        """
        thought = ""
        bash_command = command
        
        # 1. Extract THOUGHT
        if "THOUGHT:" in command:
            parts = command.split("THOUGHT:", 1)[1]
            # If code block exists, thought acts as prefix
            if "```" in parts:
                thought = parts.split("```")[0].strip()
            else:
                # If no code block, maybe the whole thing is thought? Or mixed?
                # Fallback: assume everything before first newline or till end is thought
                # But per spec, we expect code block for command.
                thought = parts.strip()

        # 2. Extract Bash Command from Code Block
        if "```" in command:
            # Supports ```bash or just ```
            try:
                # Split by ``` and take content of the first block
                # This logic assumes structure: ... ```[bash] \n content \n ``` ...
                # It handles multiple blocks by taking the first one usually, or standard loop
                segments = command.split("```")
                if len(segments) >= 3:
                    # segments[0] is prefix (thought), segments[1] is code, segments[2] is suffix
                    raw_code = segments[1]
                    # Remove "bash" or "sh" if present
                    if raw_code.startswith("bash"):
                        bash_command = raw_code[4:].strip()
                    elif raw_code.startswith("sh"):
                        bash_command = raw_code[2:].strip()
                    else:
                        bash_command = raw_code.strip()
            except Exception:
                # Fallback to full command if parsing fails
                pass
        else:
            # If no code block, check if we scraped thought. If we did, what's leftover?
            # If input was JUST "THOUGHT: ...", then command might be empty?
            # But execute expects a command. 
            # If the user intended ONLY thought, command is empty. Env.execute might fail or do nothing.
            # Let's assume if THOUGHT is present but NO code block, the rest is NOT a command.
            if "THOUGHT:" in command:
                 # If explicit thought format but no code block, maybe command is empty or implied?
                 # For safety, if we extracted thought successfully and cannot find code block, 
                 # we shouldn't execute the thought as bash.
                 pass
        
        return thought, bash_command

    def _render_anchor_state(self, context_text: str = "") -> str:
        """Render the current anchor_state dictionary into a text string."""
        raw_history = self.anchor_state.get("patch_history", [])
        if not raw_history:
            return "No execution records found in Anchor. You can proceed with exploration and reproduction."
        
        retrieved_dict = self.anchor_builder.retrieve_history(raw_history, context_text)
        patch_history = retrieved_dict.get("top_entries", [])
        analysis_feedback = retrieved_dict.get("analysis_feedback", [])
        
        # Fallback if retrieve_history somehow filtered everything despite raw_history existing
        if not patch_history and raw_history:
            patch_history = raw_history[-self.anchor_builder.top_k_history:]
        
        lines = ["[ANCHOR SYSTEM: RELEVANT PATCH HISTORY & DIAGNOSIS REPORT]\n"]
        lines.append("Review the most relevant past attempts below to avoid repeating failed strategies.\n")
        
        if analysis_feedback and len(analysis_feedback) == 3:
            lines.append("=" * 60)
            lines.append("🔍 [Anchor Strategy Analysis & Recommendation]")
            lines.append("=" * 60)
            lines.append(f"1. What was tried: {analysis_feedback[0]}")
            lines.append(f"2. Why it failed : {analysis_feedback[1]}")
            lines.append(f"3. Next step     : {analysis_feedback[2]}")
            lines.append("")
        
        for i, entry in enumerate(patch_history):
            lines.append("=" * 60)
            lines.append(f"Attempt #{entry.get('attempt_id', '?')}")
            lines.append("=" * 60)
            if "pseudo_query" in entry and entry["pseudo_query"]:
                lines.append("[Pseudo Query]:")
                for pq_line in entry["pseudo_query"]:
                    lines.append(f"  - {pq_line}")
                lines.append("")
            lines.append(f"[Diagnosis Summary]: {entry.get('diagnosis_summary', 'N/A')}")
            lines.append(f"[Rationale/Evidence]: {entry.get('diagnosis_rationale', 'N/A')}")
            lines.append(f"[Strategy Used]: {entry.get('proposal_strategy', 'N/A')}")
            lines.append(f"[Result]: {entry.get('result', 'N/A')}")
            lines.append("")
        
        lines.append("=" * 60)
        lines.append("Instruction: Analyze the above History and Recommendations. Do NOT repeat failed [Strategy Used].")
        
        return "\n".join(lines)

    # Proxy other Environment methods if necessary
    def read_file(self, path: str) -> str:
        return self.env.read_file(path)

    def get_template_vars(self) -> dict[str, Any]:
        return self.env.get_template_vars()
    
    
    def cleanup(self):
        if hasattr(self.env, "cleanup"):
            self.env.cleanup()

    @property
    def config(self):
        return self.env.config
