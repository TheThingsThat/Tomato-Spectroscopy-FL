"""Verbatim port of ExpeL's insight-extraction operators and prompt templates.

Source: ExpeL — "ExpeL: LLM Agents Are Experiential Learners" (Zhao et al., AAAI
2024), arXiv:2308.10144. Code: https://github.com/LeapLabTHU/ExpeL
  - `parse_rules`, `retrieve_rule_index`, `is_existing_rule`, `update_rules`
    are copied VERBATIM from `agent/expel.py`.
  - `FORMAT_RULES_OPERATION_TEMPLATE`, `CRITIQUE_SUMMARY_SUFFIX`, and the two
    critique templates are copied VERBATIM from `prompts/templates/human.py`
    (langchain wrappers stripped; the `{...}` slots are filled with str.format).

Licensed under the Apache License, Version 2.0 (same as the upstream ExpeL repo);
see http://www.apache.org/licenses/LICENSE-2.0 . This file is a derivative work:
the operator/parsing logic is unchanged; only the `{instruction}` system text and
the per-"trial" content are adapted from multi-step agent trajectories to our
single-step classifications (correct = success trial, incorrect = failed trial).
"""

from __future__ import annotations

import re
from typing import List, Tuple


# ============================================================================
# VERBATIM from ExpeL agent/expel.py  (do not edit — faithful port)
# ============================================================================
def parse_rules(llm_text):
    pattern = r'((?:REMOVE|EDIT|ADD|AGREE)(?: \d+|)): (?:[a-zA-Z\s\d]+: |)(.*)'
    matches = re.findall(pattern, llm_text)

    res = []
    banned_words = ['ADD', 'AGREE', 'EDIT']
    for operation, text in matches:
        text = text.strip()
        if text != '' and not any([w in text for w in banned_words]) and text.endswith('.'):
            if 'ADD' in operation:
                res.append(('ADD', text))
            else:
                res.append((operation.strip(), text))
    return (res)


def retrieve_rule_index(rules, operation):
    operation_rule_text = operation[1]
    for i in range(len(rules)):
        if rules[i][0] in operation_rule_text:
            return i


def is_existing_rule(rules, operation_rule_text):
    for i in range(len(rules)):
        if rules[i][0] in operation_rule_text:
            return True
    return False


def update_rules(rules: List[Tuple[str, int]], operations: List[Tuple[str, str]],
                 list_full: bool = False) -> List[Tuple[str, int]]:
    # remove problematic operations
    delete_indices = []
    for i in range(len(operations)):
        operation, operation_rule_text = operations[i]
        operation_type = operation.split(' ')[0]
        rule_num = int(operation.split(' ')[1]) if ' ' in operation else None

        if operation_type == 'ADD':
            if is_existing_rule(rules, operation_rule_text):
                delete_indices.append(i)
        else:
            if operation_type == 'EDIT':
                if is_existing_rule(rules, operation_rule_text):
                    rule_num = retrieve_rule_index(rules, (operation, operation_rule_text))
                    operations[i] = (f'AGREE {rule_num+1}', rules[rule_num][0])
                elif (rule_num is None) or (rule_num > len(rules)):
                    delete_indices.append(i)

            elif operation_type == 'REMOVE' or operation_type == 'AGREE':
                if not is_existing_rule(rules, operation_rule_text):
                    delete_indices.append(i)

    operations = [operations[i] for i in range(len(operations)) if i not in delete_indices]

    for op in ['REMOVE', 'AGREE', 'EDIT', 'ADD']:  # Order is important
        for i in range(len(operations)):
            operation, operation_rule_text = operations[i]
            operation_type = operation.split(' ')[0]
            if operation_type != op:
                continue

            if operation_type == 'REMOVE':
                rule_index = retrieve_rule_index(rules, (operation, operation_rule_text))
                remove_strength = 3 if list_full else 1
                rules[rule_index] = (rules[rule_index][0], rules[rule_index][1] - remove_strength)
            elif operation_type == 'AGREE':
                rule_index = retrieve_rule_index(rules, (operation, operation_rule_text))
                rules[rule_index] = (rules[rule_index][0], rules[rule_index][1] + 1)
            elif operation_type == 'EDIT':
                rule_index = int(operation.split(' ')[1]) - 1
                rules[rule_index] = (operation_rule_text, rules[rule_index][1] + 1)
            elif operation_type == 'ADD':
                rules.append((operation_rule_text, 2))
    rules = [rules[i] for i in range(len(rules)) if rules[i][1] > 0]
    rules.sort(key=lambda x: x[1], reverse=True)

    return rules


# ============================================================================
# VERBATIM prompt templates from ExpeL prompts/templates/human.py
# ============================================================================
FORMAT_RULES_OPERATION_TEMPLATE = """<OPERATION> <RULE NUMBER>: <RULE>

The available operations are: AGREE (if the existing rule is strongly relevant for the task), REMOVE (if one existing rule is contradictory or similar/duplicated to other existing rules), EDIT (if any existing rule is not general enough or can be enhanced, rewrite and improve it), ADD (add new rules that are very different from existing rules and relevant for other tasks). Each needs to CLOSELY follow their corresponding formatting below (any existing rule not edited, not agreed, nor removed is considered copied):

AGREE <EXISTING RULE NUMBER>: <EXISTING RULE>
REMOVE <EXISTING RULE NUMBER>: <EXISTING RULE>
EDIT <EXISTING RULE NUMBER>: <NEW MODIFIED RULE>
ADD <NEW RULE NUMBER>: <NEW RULE>

Do not mention the trials in the rules because all the rules should be GENERALLY APPLICABLE. Each rule should be concise and easy to follow. Any operation can be used MULTIPLE times. Do at most 4 operations and each existing rule can only get a maximum of 1 operation. """

CRITIQUE_SUMMARY_SUFFIX = dict(
    full="""Focus on REMOVE rules first, and stop ADD rule unless the new rule is VERY insightful and different from EXISTING RULES. Below are the operations you do to the above list of EXISTING RULES:
""",
    not_full="""Below are the operations you do to the above list of EXISTING RULES:
""")

human_critique_existing_rules_all_success_template = """{instruction}
Here are the trials:
{success_history}

Here are the EXISTING RULES:
{existing_rules}

By examining the successful trials, and the list of existing rules, you can perform the following operations: add, edit, remove, or agree so that the new list of rules are general and high level insights of the successful trials or proposed way of Thought so they can be used as helpful tips to different tasks in the future. Have an emphasis on tips that help the agent perform better Thought and Action. Follow the below format:

""" + FORMAT_RULES_OPERATION_TEMPLATE

human_critique_existing_rules_template = """{instruction}
Here are the two previous trials to compare and critique:
TRIAL TASK:
{task}

SUCCESSFUL TRIAL:
{success_history}

FAILED TRIAL:
{fail_history}

Here are the EXISTING RULES:
{existing_rules}

By examining and contrasting to the successful trial, and the list of existing rules, you can perform the following operations: add, edit, remove, or agree so that the new list of rules is GENERAL and HIGH LEVEL critiques of the failed trial or proposed way of Thought so they can be used to avoid similar failures when encountered with different questions in the future. Have an emphasis on critiquing how to perform better Thought and Action. Follow the below format:

""" + FORMAT_RULES_OPERATION_TEMPLATE


# ============================================================================
# Adaptation glue (our domain): fill the ExpeL templates for tomato classification
# ============================================================================
# The {instruction} slot — analogue of ExpeL's benchmark SYSTEM_CRITIQUE_* text.
COMPARE_INSTRUCTION = (
    "You will be given two predictions on a tomato-leaf disease classification task "
    "(healthy vs diseased) from named spectral features: one CORRECT and one INCORRECT. "
    "Each rule you write must be a threshold rule over the named features, in the form "
    "FEATURE <=|> THRESHOLD -> healthy|diseased, and must end with a period.")
ALL_SUCCESS_INSTRUCTION = (
    "You will be given several CORRECT predictions on a tomato-leaf disease classification "
    "task (healthy vs diseased) from named spectral features. Each rule you write must be a "
    "threshold rule over the named features, in the form FEATURE <=|> THRESHOLD -> "
    "healthy|diseased, and must end with a period.")
TASK_LINE = "Classify a tomato leaf as healthy or diseased from its named spectral features."


def numbered_rules(rule_items: List[Tuple[str, int]]) -> str:
    """Render the current (text, count) list as the numbered EXISTING RULES block."""
    if not rule_items:
        return ""
    return "\n".join(f"{i}. {text}" for i, (text, _c) in enumerate(rule_items, 1))


def build_compare_prompt(existing: List[Tuple[str, int]], success_block: str,
                         fail_block: str, list_full: bool) -> str:
    suffix = CRITIQUE_SUMMARY_SUFFIX["full"] if list_full else CRITIQUE_SUMMARY_SUFFIX["not_full"]
    body = human_critique_existing_rules_template.format(
        instruction=COMPARE_INSTRUCTION, task=TASK_LINE,
        success_history=success_block, fail_history=fail_block,
        existing_rules=numbered_rules(existing) or "(none)")
    return body + "\n" + suffix


def build_all_success_prompt(existing: List[Tuple[str, int]], success_block: str,
                             list_full: bool) -> str:
    suffix = CRITIQUE_SUMMARY_SUFFIX["full"] if list_full else CRITIQUE_SUMMARY_SUFFIX["not_full"]
    body = human_critique_existing_rules_all_success_template.format(
        instruction=ALL_SUCCESS_INSTRUCTION, success_history=success_block,
        existing_rules=numbered_rules(existing) or "(none)")
    return body + "\n" + suffix
