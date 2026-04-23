import json
import logging
import re
from typing import Any, Dict, List, Optional

from minisweagent import Model

logger = logging.getLogger(__name__)

class AnchorBuilder:
    def __init__(self, model: Model, top_k_history: int = 3):
        self.model = model
        self.top_k_history = top_k_history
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
            "  \"result\": \"Outcome (e.g., Failed with Error)\",\n"
            "  \"pseudo_query\": [\n"
            "    \"problem description\",\n"
            "    \"action taken\",\n"
            "    \"constraint/avoidance\",\n"
            "    \"result: outcome\"\n"
            "  ]\n"
            "}\n"
            "NOTE: `pseudo_query` must be exactly a list of 4 short strings summarizing problem, action, constraint, and result. Analyze based on provided logs only."
        )

        self.pseudo_query_prompt = (
            "Role: Repair Intent Summarizer\n"
            "Task: Generate a 4-line pseudo query representing the core intent of the current debug context or failure.\n"
            "Output must be a JSON object containing a `pseudo_query` list of 4 short strings: [problem, action, constraint/avoid, result].\n"
            "Rules: short, concise, no line numbers, no raw logs.\n\n"
            "### OUTPUT FORMAT (JSON Only)\n"
            "{\n"
            "  \"pseudo_query\": [\n"
            "    \"problem description\",\n"
            "    \"action taken\",\n"
            "    \"constraint/avoidance\",\n"
            "    \"result: outcome\"\n"
            "  ]\n"
            "}\n"
        )
        
        self.analysis_feedback_prompt = (
            "Role: Debugging Strategy Analyst\n"
            "Task: Given the current failing context and the top matched historical attempts, provide a synthesized analysis and recommendation.\n"
            "Input: The user will provide 'Current Failure Context' and 'Retrieved History'.\n\n"
            "### RULES\n"
            "1. Be extremely concise and objective.\n"
            "2. Identify 'What was tried' in the past (based on the history).\n"
            "3. Identify 'Why it failed' (or why it might not apply directly).\n"
            "4. Provide 'Next step' recommendation for the agent to avoid repeating mistakes or to adapt the past success.\n"
            "5. Output must be a pure JSON array of 3 strings corresponding to the 3 points above.\n\n"
            "### OUTPUT FORMAT (JSON Only)\n"
            "{\n"
            "  \"analysis_feedback\": [\n"
            "    \"(What was tried) ...\",\n"
            "    \"(Why it failed / Context gap) ...\",\n"
            "    \"(Next step) ...\"\n"
            "  ]\n"
            "}\n"
        )

    def _is_trigger_command(self, command: str) -> bool:
        """
        Determines if the command is a significant execution/build step 
        for Python, JS/TS, or Go that requires an Anchor check.
        """
        parts = command.strip().split()
        if not parts:
            return False
        
        prog = parts[0]
        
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

    def build_pseudo_query(self, context_text: str) -> List[str]:
        messages = [
            {"role": "system", "content": self.pseudo_query_prompt},
            {"role": "user", "content": f"### Context\n{context_text[:5000]}"},
        ]
        try:
            response = self.model.query(messages)
            content = response["content"]

            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            updates = json.loads(content.strip())
            return updates.get("pseudo_query", [])
        except Exception as e:
            logger.error(f"Error generating pseudo query: {e}")
            return []

    def _score_pseudo_query(self, q1: List[str], q2: List[str]) -> float:
        if not q1 or not q2:
            return 0.0
        
        def tokenize(strings):
            text = " ".join(strings).lower()
            return set(re.findall(r'\w+', text))

        tokens1 = tokenize(q1)
        tokens2 = tokenize(q2)
        
        if not tokens1 or not tokens2:
            return 0.0
            
        intersection = tokens1.intersection(tokens2)
        union = tokens1.union(tokens2)
        
        score = len(intersection) / len(union) if union else 0.0
        
        return score

    def retrieve_history(self, patch_history: List[Dict[str, Any]], context_text: str) -> Dict[str, Any]:
        if not patch_history:
            return {"top_entries": [], "analysis_feedback": []}
            
        generated_query = self.build_pseudo_query(context_text)
        
        if not generated_query:
            # Fallback to returning the latest `top_k_history` if pseudo query generation fails
            return {
                "top_entries": patch_history[-self.top_k_history:],
                "analysis_feedback": []
            }
            
        scored_history = []
        for entry in patch_history:
            stored_query = entry.get("pseudo_query", [])
            # Fallback for old history without pseudo_query
            if not stored_query and "diagnosis_summary" in entry:
                stored_query = [entry.get("diagnosis_summary", ""), entry.get("proposal_strategy", ""), "", entry.get("result", "")]

            score = self._score_pseudo_query(generated_query, stored_query)
            scored_history.append((score, entry))
            
        # Sort by score descending
        scored_history.sort(key=lambda x: x[0], reverse=True)
        
        # Return top-k
        top_entries = [entry for score, entry in scored_history[:self.top_k_history]]
        
        # Sort them back by attempt_id chronological
        top_entries.sort(key=lambda x: x.get("attempt_id", 0))
        
        # Generate Synthesized Feedback
        feedback = self.generate_analysis_feedback(top_entries, context_text)
        
        return {
            "top_entries": top_entries,
            "analysis_feedback": feedback
        }

    def generate_analysis_feedback(self, top_entries: List[Dict[str, Any]], context_text: str) -> List[str]:
        if not top_entries:
            return []
            
        history_text = "\n".join([
            f"Attempt #{e.get('attempt_id', '?')}:\n"
            f"  Diagnosis: {e.get('diagnosis_summary', '')}\n"
            f"  Strategy: {e.get('proposal_strategy', '')}\n"
            f"  Result: {e.get('result', '')}"
            for e in top_entries
        ])
        
        user_prompt = (
            f"Current Failure Context:\n{context_text}\n\n"
            f"Retrieved History:\n{history_text}\n"
        )
        
        messages = [
            {"role": "system", "content": self.analysis_feedback_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        try:
            response = self.model.query(messages)
            content = response.get("content", "").strip()
            
            # Extract JSON
            match = re.search(r'```json\n(.*?)\n```', content, re.DOTALL)
            if match:
                parsed = json.loads(match.group(1))
            else:
                parsed = json.loads(content)
                
            return parsed.get("analysis_feedback", [])
        except Exception as e:
            print(f"Error generating analysis feedback: {e}")
            return []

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