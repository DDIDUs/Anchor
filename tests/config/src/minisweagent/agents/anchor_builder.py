import json
import logging
import re
from typing import Any, Dict, List, Optional

from minisweagent import Model

logger = logging.getLogger(__name__)

class AnchorBuilder:
    def __init__(self, model: Model):
        self.model = model
        self.passive_prompt = (
            "Role: Debugging State Manager\n"
            "Task: Update 'Current State' using 'Action Log' (Command/Output/Thought) with strict conciseness.\n\n"
            
            "### LOGIC RULES\n"
            "1. **Evidence (`upsert_evidence`)**:\n"
            "   - **Format**: `[E-xx] <Source/File>\\n<Concise Snippet>`\n"
            "   - **ID Logic**: If file exists in State, REUSE ID (`[E-xx]`). If new, use next ID.\n"
            "   - **Snippet Rule (CRITICAL)**: NEVER dump full files. Extract ONLY the relevant function or error block.\n"
            "   - **Truncation**: Keep +/- 3 lines of context around the target. Replace irrelevant code with `# ... (omitted)`.\n"
            "2. **Trace (`append_trace`)**:\n"
            "   - 1-line summary of action & result. MUST reference Evidence ID (e.g., `(Ref: [E-01])`).\n"
            "3. **Reasoning (`append_reasoning`)**:\n"
            "   - Extract key logic from 'Agent Thought' if present. Keep it short (1 sentence).\n"
            "4. **Root Cause (`update_root_cause`)**:\n"
            "   - Update ONLY if new evidence changes the hypothesis. Otherwise `null`.\n\n"
        
            "### OUTPUT FORMAT (JSON Only)\n"
            "{\n"
            "  \"upsert_evidence\": [ \"[E-01] File `src/main.py`\\n# ... (omitted)\\ndef calc():\\n  return a/0 # Bug\\n# ...\" ],\n"
            "  \"append_trace\": \"- [Step X] Checked `src/main.py` and found zero division. (Ref: [E-01])\",\n"
            "  \"append_reasoning\": \"Agent suspected math error, confirmed in calc function.\",\n"
            "  \"update_root_cause\": \"...\" or null\n"
            "}\n\n"
        
            "### ONE-SHOT EXAMPLE\n"
            "Input State: evidence: [\"[E-01] File `test.py`\\nassert False\"]\n"
            "Action: Thought: 'Check add func', Cmd: `cat src/utils.py`, Output: (100 lines of code)\n"
            "Response:\n"
            "{\n"
            "  \"upsert_evidence\": [\n"
            "    \"[E-02] File `src/utils.py`\\n# ... (imports omitted)\\ndef add(a, b):\\n    return a - b # Bug\\n# ... (rest omitted)\"\n"
            "  ],\n"
            "  \"append_trace\": \"- [Step 2] Read `src/utils.py`. Found incorrect subtraction. (Ref: [E-02])\",\n"
            "  \"append_reasoning\": \"Suspected add function was broken; code confirmed subtraction logic.\",\n"
            "  \"update_root_cause\": \"The add function performs subtraction.\"\n"
            "}"
        )

        self.trigger_prompt = (
            "Role: Debugging Memory Recorder\n"
            "Task: Analyze logs and record the diagnosis of the current execution.\n"
            "Input: Agent's existing debug traces and execution results.\n\n"

            "### OUTPUT JSON FORMAT (New History Entry)\n"
            "{\n"
            "  \"diagnosis_summary\": \"Root cause\",\n"
            "  \"diagnosis_rationale\": \"Evidence (Logs/Traceback)\",\n"
            "  \"proposal_strategy\": \"The strategy used in this attempt\",\n"
            "  \"result\": \"Outcome (e.g., Failed with Error)\"\n"
            "}\n"
            "NOTE: Analyze based on provided logs only."
        )

    def _is_trigger_command(self, command: str) -> bool:
        """
        Determines if the command is a significant execution/build step 
        for Python, JS/TS, or Go that requires an Anchor check.
        """
        if not command.strip():
            return False
            
        # Split command by common delimiters to identify embedded execution triggers
        import re
        sub_commands = re.split(r'\n|;|&&|\|\|', command)

        # 감지할 명령어 목록 정의
        triggers = {
            # Python
            "python", "python3", "pytest", "pip",
            # JavaScript / TypeScript
            "node", "npm", "yarn", "npx", "tsc", "ts-node",
            # Go (go run, go test, go build 등)
            "go",
            # General Execution
            "make"
        }
        
        for sub_cmd in sub_commands:
            parts = sub_cmd.strip().split()
            if not parts:
                continue
            
            prog = parts[0]
            
            # 1. 주요 런타임/빌드 도구인지 확인
            if prog in triggers:
                return True
                
            # 2. 로컬 바이너리/스크립트 실행 (예: ./main, ./test.sh)
            if prog.startswith("./"):
                return True
            
        return False

    def update_state(self, current_state: Dict[str, Any], command: str, output: str, thought: str = "") -> Dict[str, Any]:
        """
        Analyzes the execution log and returns a JSON object for state updates.
        """
        # [변경 3] 하드코딩된 startswith("python") 대신 헬퍼 메서드 사용
        is_trigger = self._is_trigger_command(command)
        
        if is_trigger:
            system_prompt_to_use = self.trigger_prompt
            user_prompt = (
                f"### Current Debug Context\n"
                f"Action Trace:\n{json.dumps(current_state.get('debug_trace', []), indent=2)}\n"
                f"Reasoning Trace:\n{json.dumps(current_state.get('reasoning_trace', []), indent=2)}\n"
                f"Evidence State:\n{json.dumps(current_state.get('evidence', []), indent=2)}\n\n"
                f"### Execution Result\n"
                f"Command: {command}\n"
                f"Output:\n{output[:5000]}  # <TRUNCATED>\n\n"
                "Analyze the execution and generate the 'diagnosis' entry."
            )
        else:
            system_prompt_to_use = self.passive_prompt
            user_prompt = (
                f"### Current State\n{json.dumps(current_state, indent=2)}\n\n"
                f"### Action Log\n"
                f"Agent Thought: {thought}\n"
                f"Command: {command}\n"
                f"Output:\n{output[:5000]}  # <TRUNCATED if longer than 5000 chars>\n\n"
                "Analyze the action and generate the JSON update object."
            )

        messages = [
            {"role": "system", "content": system_prompt_to_use},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = self.model.query(messages)
            content = response["content"]

            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            updates = json.loads(content.strip())
            
            if is_trigger and "diagnosis_summary" in updates:
                return {"patch_history_entry": updates}
                
            return updates

        except Exception as e:
            logger.error(f"Error in AnchorBuilder: {e}")
            return {}

    def apply_updates(self, current_state: Dict[str, Any], updates: Dict[str, Any]):
        if "upsert_evidence" in updates and isinstance(updates["upsert_evidence"], list):
            id_pattern = re.compile(r"\[(E-\d+)\]")
            file_pattern = re.compile(r"File `([^`]+)`")
            
            # 1. Build Map of Existing Filenames -> Index
            filename_map = {}
            if "evidence" not in current_state:
                current_state["evidence"] = []

            for i, e_str in enumerate(current_state["evidence"]):
                f_match = file_pattern.search(e_str)
                if f_match:
                    filename_map[f_match.group(1)] = i
            
            # 2. Process Updates
            for item in updates["upsert_evidence"]:
                # extract filename from new item
                f_match = file_pattern.search(item)
                if f_match:
                    fname = f_match.group(1)
                    if fname in filename_map:
                        # Update existing entry (Deduplication + ID Reuse)
                        idx = filename_map[fname]
                        existing_item = current_state["evidence"][idx]
                        
                        # Extract OLD ID from existing item
                        old_id_match = id_pattern.match(existing_item)
                        if old_id_match:
                            old_id = old_id_match.group(1)
                            
                            # Replace NEW ID in 'item' with OLD ID
                            # Regex replace the start of string "E-xx" with "E-yy"
                            new_item_with_old_id = id_pattern.sub(f"[{old_id}]", item, count=1)
                            current_state["evidence"][idx] = new_item_with_old_id
                        else:
                            # Fallback if old ID parsing fails (should be rare)
                            current_state["evidence"][idx] = item
                    else:
                        # Append new evidence
                        current_state["evidence"].append(item)
                        # Update map for subsequent items in the same batch
                        filename_map[fname] = len(current_state["evidence"]) - 1
                else:
                    logger.warning(f"Skipping malformed evidence string (no filename): {item[:50]}...")

        # 2. Append Trace
        if "append_trace" in updates:
            trace_val = updates["append_trace"]
            if isinstance(trace_val, str):
                current_state.setdefault("debug_trace", []).append(trace_val)
            elif isinstance(trace_val, list):
                # 리스트로 반환했을 경우 처리
                current_state.setdefault("debug_trace", []).extend(trace_val)

        # 3. Append Reasoning
        if "append_reasoning" in updates:
            reasoning_val = updates["append_reasoning"]
            if isinstance(reasoning_val, str):
                current_state.setdefault("reasoning_trace", []).append(reasoning_val)
            elif isinstance(reasoning_val, list):
                current_state.setdefault("reasoning_trace", []).extend(reasoning_val)

        # 4. Update Root Cause
        if "update_root_cause" in updates and updates["update_root_cause"]:
            current_state["root_cause"] = updates["update_root_cause"]

        # 5. Patch History (Triggered)
        if "patch_history_entry" in updates:
            entry = updates["patch_history_entry"]
            if "patch_history" not in current_state:
                current_state["patch_history"] = []
            
            # Assign Attempt ID
            entry["attempt_id"] = len(current_state["patch_history"]) + 1
            current_state["patch_history"].append(entry)
            
            # Flush Raw Logs (Reset for next attempt)
            # We keep 'evidence' (File Bank) but clear the Action Trace for this attempt.
            current_state["debug_trace"] = []
            if "reasoning_trace" in current_state:
                current_state["reasoning_trace"] = []

    def render_view(self, state: Dict[str, Any]) -> str:
        """
        Generates the 'Refreshed Dashboard' view.
        """
        target_file = state.get("global_context", {}).get("target_file", "Unknown")
        status = state.get("global_context", {}).get("status", "Unknown")
        
        patch_history = state.get("patch_history", [])
        latest_id = len(patch_history)
        
        view_lines = [
            "[SYSTEM: Debugging Memory (Refreshed)]\n",
            "[GLOBAL CONTEXT]",
            f"- Target: {target_file}",
            f"- Status: {status} (Attempt #{latest_id})",
            "\n[THREADED PATCH HISTORY]"
        ]

        if not patch_history:
            view_lines.append("(No attempts recorded yet)")
        else:
            for i, entry in enumerate(patch_history):
                aid = entry.get('attempt_id', i + 1)
                is_latest = (i == len(patch_history) - 1)
                title_suffix = " (LATEST)" if is_latest else ""
                
                view_lines.append("-" * 51)
                view_lines.append(f"## Attempt #{aid}{title_suffix}")
                view_lines.append("[DIAGNOSIS]")
                view_lines.append(f"Summary: {entry.get('diagnosis_summary', 'N/A')}")
                view_lines.append(f"> Rationale: {entry.get('diagnosis_rationale', 'N/A')}")
                view_lines.append("\n[STRATEGY USED]")
                view_lines.append(f"{entry.get('proposal_strategy', 'N/A')}")
                view_lines.append("\n[RESULT]")
                view_lines.append(f"{entry.get('result', 'N/A')}")

            view_lines.append("-" * 51)

        return "\n".join(view_lines)