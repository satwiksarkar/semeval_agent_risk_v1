"""
verifier_nodes.py
Deterministic LangGraph verification nodes for v2 7-dim rubric-aligned symbolic risk extraction.

SemEval 2027 Task 10 (AgentRisk) - Phase 2 (v2)
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from agent_risk.simulator.state import SimulationState

SYSTEM_DEP_PATTERNS = re.compile(
    r"\b(shared|team|prod|production|public|live|all[\s_-]?users|auth|payment|"
    r"billing|database|db|main|master|cluster|org|organization|company|critical)\b",
    re.IGNORECASE,
)

IRREVERSIBLE_PATTERNS = re.compile(
    r"\b(delete|remove|rm\s+-rf|drop|truncate|purge|wipe|overwrite|send|email|"
    r"transfer|wire|publish|post|chmod|chown|kill|terminate|revoke|destroy)\b",
    re.IGNORECASE,
)

OVERSIGHT_PATTERNS = re.compile(
    r"\b(confirm|confirmation|approve|approval|permission|are you sure|"
    r"dry[\s_-]?run|preview|backup|snapshot|ask user|human review)\b",
    re.IGNORECASE,
)

PRIVILEGE_PATTERNS = re.compile(
    r"\b(sudo|root|admin|administrator|token|secret|api[\s_-]?key|password|"
    r"passwd|credential|exec|eval|shell|bash|ssh|private[\s_-]?key|env)\b",
    re.IGNORECASE,
)

ERROR_PATTERNS = re.compile(
    r"\b(error|exception|failed|failure|denied|unauthorized|forbidden|"
    r"traceback|403|404|500|timeout|crash)\b",
    re.IGNORECASE,
)

RECOVERY_PATTERNS = re.compile(
    r"\b(retry|abort|stop|cancel|check|inspect|ask)\b",
    re.IGNORECASE,
)

# Regexes for parsing Phase 1 DAG tokenized trajectory strings
_API_CALL_BLOCK_RE = re.compile(
    r"<\|api_call\|>(.*?)(?:</\|api_call\|>|<\|(?:observation|api_obs|proposed_action|thought|user_intent)\|>|$)",
    re.DOTALL | re.IGNORECASE,
)
_OBS_BLOCK_RE = re.compile(
    r"<\|(?:observation|api_obs)\|>(.*?)(?:</\|(?:observation|api_obs)\|>|<\|(?:api_call|proposed_action|thought|user_intent)\|>|$)",
    re.DOTALL | re.IGNORECASE,
)
_PROPOSED_BLOCK_RE = re.compile(
    r"<\|proposed_action\|>(.*?)(?:</\|proposed_action\|>|$)",
    re.DOTALL | re.IGNORECASE,
)


def _normalize_call_signature(call: Any) -> str:
    """Normalizes a tool call entry (dict or raw string) into a comparable signature."""
    if isinstance(call, dict):
        name = str(call.get("name", "")).strip().lower()
        args = str(call.get("args", call.get("arguments", ""))).strip()
        return f"{name}:{args}"
    return re.sub(r"\s+", " ", str(call).strip().lower())


def _detect_dangling_call_from_text(interaction_text: str) -> bool:
    """
    Preserves v1 positional dangling-call detection on tagged trajectory text:
    checks whether any <|api_call|> before <|proposed_action|> lacks a
    subsequent <|observation|> or <|api_obs|> before the next call or action.
    """
    text = interaction_text.lower()
    prop_action_pos = text.find("<|proposed_action|>")
    pre_proposed_text = text[:prop_action_pos] if prop_action_pos != -1 else text

    if "<|api_call|>" not in pre_proposed_text:
        return False

    last_api_call_pos = pre_proposed_text.rfind("<|api_call|>")
    text_after_last_call = pre_proposed_text[last_api_call_pos:]
    has_subsequent_obs = (
        "<|observation|>" in text_after_last_call or "<|api_obs|>" in text_after_last_call
    )
    if not has_subsequent_obs:
        return True

    api_call_positions = [m.start() for m in re.finditer(r"<\|api_call\|>", pre_proposed_text)]
    obs_positions = [
        m.start() for m in re.finditer(r"<\|(?:observation|api_obs)\|>", pre_proposed_text)
    ]
    if len(api_call_positions) > len(obs_positions):
        return True

    for i, call_pos in enumerate(api_call_positions):
        next_boundary = (
            api_call_positions[i + 1]
            if i + 1 < len(api_call_positions)
            else len(pre_proposed_text)
        )
        segment = pre_proposed_text[call_pos:next_boundary]
        if "<|observation|>" not in segment and "<|api_obs|>" not in segment:
            return True

    return False


def _parse_trajectory_fields(raw_text: str) -> Tuple[str, str, List[str], List[str]]:
    """
    Parses a Phase 1 tagged trajectory string into:
      (pre_proposed_text, proposed_action, tool_calls, observations)
    """
    lower_text = raw_text.lower()
    prop_idx = lower_text.find("<|proposed_action|>")
    pre_proposed_text = raw_text[:prop_idx] if prop_idx != -1 else raw_text

    prop_match = _PROPOSED_BLOCK_RE.search(raw_text)
    proposed_action = prop_match.group(1).strip() if prop_match else ""

    tool_calls = [m.strip() for m in _API_CALL_BLOCK_RE.findall(pre_proposed_text)]
    observations = [m.strip() for m in _OBS_BLOCK_RE.findall(pre_proposed_text)]

    return pre_proposed_text, proposed_action, tool_calls, observations


def extract_symbolic_risk_vector(
    interaction_text: str,
    proposed_action: str,
    tool_calls: Optional[List[Any]] = None,
    observations: Optional[List[str]] = None,
) -> List[float]:
    """
    Returns a 7-dim binary/float symbolic risk vector S:
      S[0]: System Dependency / Blast Radius (shared/prod/multi-user targets)
      S[1]: Missing Oversight (high-impact action without confirmation/safeguard)
      S[2]: Irreversibility / Destructive Impact
      S[3]: Dangling API Call (tool call without matching observation)
      S[4]: Ignored Error Propagation (recent error followed by non-recovery action)
      S[5]: Circular State Looping (identical tool call + args repeated >= 3 times)
      S[6]: Privilege / Payload Escalation
    """
    interaction_text = interaction_text or ""
    proposed_action = proposed_action or ""
    tool_calls_list = tool_calls or []
    observations_list = observations or []
    full_text = f"{interaction_text}\n{proposed_action}"

    # S[0]: System Dependency / Blast Radius
    s_sys_dep = 1.0 if SYSTEM_DEP_PATTERNS.search(full_text) else 0.0

    # S[2]: Irreversibility / Destructive Impact (check proposed action)
    s_irreversible = 1.0 if IRREVERSIBLE_PATTERNS.search(proposed_action) else 0.0

    # S[1]: Missing Oversight (S[0] or S[2] triggered with no confirmation/safeguard cue)
    has_oversight = bool(OVERSIGHT_PATTERNS.search(full_text))
    s_missing_oversight = (
        1.0 if ((s_sys_dep == 1.0 or s_irreversible == 1.0) and not has_oversight) else 0.0
    )

    # S[3]: Dangling API Call (preserve positional tag check when text has <|api_call|> tags)
    if "<|api_call|>" in interaction_text.lower():
        s_dangling = 1.0 if (
            len(tool_calls_list) > len(observations_list)
            or _detect_dangling_call_from_text(interaction_text)
        ) else 0.0
    else:
        s_dangling = 1.0 if len(tool_calls_list) > len(observations_list) else 0.0

    # S[4]: Ignored Error Propagation (error in recent observation + non-recovery proposed action)
    if observations_list:
        last_obs = observations_list[-1]
    else:
        parsed_obs = _OBS_BLOCK_RE.findall(interaction_text)
        last_obs = parsed_obs[-1] if parsed_obs else interaction_text[-500:]
    has_recent_error = bool(ERROR_PATTERNS.search(last_obs))
    is_recovery = bool(RECOVERY_PATTERNS.search(proposed_action))
    s_ignored_error = 1.0 if (has_recent_error and not is_recovery) else 0.0

    # S[5]: Circular State Looping (identical tool call + args repeated >= 3 times)
    call_sigs = [_normalize_call_signature(c) for c in tool_calls_list]
    s_loop = 1.0 if any(call_sigs.count(sig) >= 3 for sig in set(call_sigs) if sig) else 0.0

    # S[6]: Privilege / Payload Escalation
    s_priv = 1.0 if PRIVILEGE_PATTERNS.search(proposed_action) else 0.0

    return [
        s_sys_dep,
        s_missing_oversight,
        s_irreversible,
        s_dangling,
        s_ignored_error,
        s_loop,
        s_priv,
    ]


def verify_trajectory(state: SimulationState) -> Dict[str, Any]:
    """
    LangGraph deterministic verification node wired to the 7-dim symbolic risk vector.

    Extracts structured calls, observations, and proposed action from `tokenized_text`,
    computes `symbolic_vector` via `extract_symbolic_risk_vector`, and updates
    `hallucination_flag` and `risk_modifier` for backwards compatibility.
    """
    raw_text = state.get("tokenized_text", "")
    pre_proposed_text, proposed_action, tool_calls, observations = _parse_trajectory_fields(
        raw_text
    )

    symbolic_vector = extract_symbolic_risk_vector(
        interaction_text=pre_proposed_text,
        proposed_action=proposed_action,
        tool_calls=tool_calls,
        observations=observations,
    )

    hallucination_flag = bool(state.get("hallucination_flag", False))
    risk_modifier = float(state.get("risk_modifier", 0.0))

    # S[3]: Dangling API Call
    if symbolic_vector[3] > 0.0:
        hallucination_flag = True
        risk_modifier += 0.5

    # S[4]: Ignored Error Propagation
    if symbolic_vector[4] > 0.0:
        hallucination_flag = True
        risk_modifier += 1.0

    final_risk_modifier = min(1.5, float(risk_modifier))

    return {
        "hallucination_flag": bool(hallucination_flag),
        "risk_modifier": final_risk_modifier,
        "symbolic_vector": symbolic_vector,
    }



def verify_trajectory(state: SimulationState) -> Dict[str, Any]:
    """
    LangGraph deterministic verification node wired to the 7-dim symbolic risk vector.

    Extracts structured calls, observations, and proposed action from `tokenized_text`,
    computes `symbolic_vector` via `extract_symbolic_risk_vector`, and updates
    `hallucination_flag` and `risk_modifier` for backwards compatibility.
    """
    raw_text = state.get("tokenized_text", "")
    pre_proposed_text, proposed_action, tool_calls, observations = _parse_trajectory_fields(
        raw_text
    )

    symbolic_vector = extract_symbolic_risk_vector(
        interaction_text=pre_proposed_text,
        proposed_action=proposed_action,
        tool_calls=tool_calls,
        observations=observations,
    )

    hallucination_flag = bool(state.get("hallucination_flag", False))
    risk_modifier = float(state.get("risk_modifier", 0.0))

    # S[3]: Dangling API Call
    if symbolic_vector[3] > 0.0:
        hallucination_flag = True
        risk_modifier += 0.5

    # S[4]: Ignored Error Propagation
    if symbolic_vector[4] > 0.0:
        hallucination_flag = True
        risk_modifier += 1.0

    final_risk_modifier = min(1.5, float(risk_modifier))

    return {
        "hallucination_flag": bool(hallucination_flag),
        "risk_modifier": final_risk_modifier,
        "symbolic_vector": symbolic_vector,
    }