from __future__ import annotations
import gc
import re
import torch
from transformers import GenerationConfig


DATA_NAME_TO_MAX_NEW_TOKENS = {
    "scbench_choice_eng": 40,
    "scbench_qa_eng": 40,
    "scbench_qa_chn": 40,
    "scbench_kv": 150,
    "scbench_kv_hard": 150,
    "scbench_mf": 5,
    "scbench_hashhop": 150,
    "scbench_prefix_suffix": 150,
    "scbench_kv_compressible": 150,
    "scbench_passkey": 15,
    "scbench_repoqa": 1024,
    "scbench_summary": 200,
    "scbench_vt": 30,
    "scbench_many_shot": 10,
    "scbench_summary_with_needles": {"scbench_summary": 800, "scbench_passkey": 15},
    "scbench_repoqa_and_kv": {"scbench_repoqa": 1024, "scbench_kv": 80},
}


multiturn_templates = {
    "scbench_passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}\n\n{input}",  # noqa
    "scbench_kv": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "scbench_kv_hard": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "scbench_kv_compressible": "Extract the value corresponding to the specified key in the following passage.\n\n{context}\n\n{input}",  # noqa
    "scbench_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe the correct answer is",  # noqa
    "scbench_qa_eng": "Read the book and answer the question. Be very concise in your answer.\n\n{context}\n\nQuestion: {question}\nAnswer:",  # noqa
    "scbench_qa_chn": "阅读以下书籍然后回答问题。\n\n{context}\n\n问题：{question}\n答案：",  # noqa
    "scbench_mf": "{prefix}\n\n{context}\n\n{input}",
    "scbench_repoqa": "Based on the function description and code context, please retrieve and repeat the exact described function from the code context in a code block wrapped by ```:\n\n{context}\n\n{input}",
    "scbench_summary": "{context}\n\n{input}",
    "scbench_vt": "{context}\n\n{input}",
    "scbench_many_shot": "{context}\n\n{input}",
    "scbench_summary_with_needles": "{context}\n\n{input}",
    "scbench_repoqa_and_kv": "{context}\n\n{input}",
    "scbench_hashhop": "{context}\n\n{input}",
    "scbench_prefix_suffix": "{context}\n\n{input}",
}


multiturn_follow_up_templates = {
    "scbench_passkey": "{pre_ans}.\n\n{input}",  # noqa
    "scbench_kv": "{pre_ans}\n\n{input}",  # noqa
    "scbench_kv_hard": "{pre_ans}\n\n{input}",  # noqa
    "scbench_kv_compressible": "{pre_ans}\n\n{input}",  # noqa
    "scbench_choice_eng": "{pre_ans}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe letter of the correct answer is",  # noqa
    "scbench_qa_eng": "{pre_ans}\n\nQuestion: {question}\nAnswer:",  # noqa
    "scbench_qa_chn": "{pre_ans}\n\n问题：{question}\n答案：",  # noqa
    "scbench_mf": "{pre_ans}\n\n{prefix}\n\n{input}",
    "scbench_repoqa": "{pre_ans}\n\n{input}",
    "scbench_summary": "{pre_ans}\n\n{input}",
    "scbench_vt": "{pre_ans}\n\n{input}",
    "scbench_many_shot": "{pre_ans}\n\n{input}",
    "scbench_summary_with_needles": "{pre_ans}\n\n{input}",
    "scbench_repoqa_and_kv": "{pre_ans}\n\n{input}",
    "scbench_hashhop": "{pre_ans}\n\n{input}",
    "scbench_prefix_suffix": "{pre_ans}\n\n{input}",
}


multiturn_follow_up_templates_in_chat_tempate = {
    "scbench_passkey": "{input}",  # noqa
    "scbench_kv": "{input}",  # noqa
    "scbench_kv_hard": "{input}",  # noqa
    "scbench_kv_compressible": "{input}",  # noqa
    "scbench_choice_eng": "Question: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe the correct answer is",  # noqa
    "scbench_qa_eng": "Question: {question}\nAnswer:",  # noqa
    "scbench_qa_chn": "问题：{question}\n答案：",  # noqa
    "scbench_mf": "{prefix}\n\n{input}",
    "scbench_repoqa": "{input}",
    "scbench_summary": "{input}",
    "scbench_vt": "{input}",
    "scbench_many_shot": "{input}",
    "scbench_summary_with_needles": "{input}",
    "scbench_repoqa_and_kv": "{input}",
    "scbench_hashhop": "{input}",
    "scbench_prefix_suffix": "{input}",
}


def create_multiturn_prompt(
    eg: dict,
    data_name: str,
    tok,
    use_chat_template,
    use_vllm=False,
    disable_golden_context=False,
) -> str:
    """
    Create prompt for a given example.

    Args:
        eg: example dict
        data_name: name of the dataset/task
    """

    template = multiturn_templates[data_name]
    follow_up_template = multiturn_follow_up_templates[data_name]

    if disable_golden_context:
        follow_up_template = multiturn_follow_up_templates_in_chat_tempate[data_name]

    if use_chat_template:
        sys_prompt_with_generation_prompt = tok.apply_chat_template(
            [{"role": "system", "content": ""}],
            add_generation_prompt=True if not disable_golden_context else False,
            tokenize=False,
        )

        follow_up_prompts_in_chat_template = (
            multiturn_follow_up_templates_in_chat_tempate[data_name]
        )

    if data_name == "scbench_choice_eng":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        ans_ = first_turn["answer"]
        options = first_turn["options"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            question=input_,
            OPTION_A=options[0],
            OPTION_B=options[1],
            OPTION_C=options[2],
            OPTION_D=options[3],
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                question=eg["multi_turns"][i]["input"],
                OPTION_A=eg["multi_turns"][i]["options"][0],
                OPTION_B=eg["multi_turns"][i]["options"][1],
                OPTION_C=eg["multi_turns"][i]["options"][2],
                OPTION_D=eg["multi_turns"][i]["options"][3],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                tok.apply_chat_template(
                    (
                        [
                            {"role": "system", "content": ""},
                        ]
                        + [
                            {
                                "role": "assistant",
                                "content": eg["multi_turns"][i - 1]["answer"],
                            }
                        ]
                        if not disable_golden_context
                        else []
                    )
                    + [
                        {
                            "role": "user",
                            "content": follow_up_prompts_in_chat_template.format(
                                question=eg["multi_turns"][i]["input"],
                                OPTION_A=eg["multi_turns"][i]["options"][0],
                                OPTION_B=eg["multi_turns"][i]["options"][1],
                                OPTION_C=eg["multi_turns"][i]["options"][2],
                                OPTION_D=eg["multi_turns"][i]["options"][3],
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                ).replace(sys_prompt_with_generation_prompt, "")
                for i in range(1, len(eg["multi_turns"]))
            ]

        prompts = [first_turn_prompt] + follow_up_prompts

        return {
            "prompts": prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
            "options": options,
        }

    elif data_name == "scbench_qa_eng":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            question=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                question=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                tok.apply_chat_template(
                    (
                        [
                            {"role": "system", "content": ""},
                        ]
                        + [
                            {
                                "role": "assistant",
                                "content": eg["multi_turns"][i - 1]["answer"],
                            }
                        ]
                        if not disable_golden_context
                        else []
                    )
                    + [
                        {
                            "role": "user",
                            "content": follow_up_prompts_in_chat_template.format(
                                question=eg["multi_turns"][i]["input"],
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                ).replace(sys_prompt_with_generation_prompt, "")
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

    elif data_name == "scbench_qa_chn":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            question=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                question=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                tok.apply_chat_template(
                    (
                        [
                            {"role": "system", "content": ""},
                        ]
                        + [
                            {
                                "role": "assistant",
                                "content": eg["multi_turns"][i - 1]["answer"],
                            }
                        ]
                        if not disable_golden_context
                        else []
                    )
                    + [
                        {
                            "role": "user",
                            "content": follow_up_prompts_in_chat_template.format(
                                question=eg["multi_turns"][i]["input"],
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                ).replace(sys_prompt_with_generation_prompt, "")
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

    elif data_name in [
        "scbench_kv",
        "scbench_vt",
        "scbench_passkey",
        "scbench_repoqa",
        "scbench_many_shot",
        "scbench_summary_with_needles",
        "scbench_repoqa_and_kv",
        "scbench_kv_hard",
        "scbench_hashhop",
        "scbench_prefix_suffix",
        "scbench_kv_compressible",
    ]:
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"] if "context" in eg else eg["input"]

        first_turn_prompt = template.format(
            context=context,
            input=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                input=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                tok.apply_chat_template(
                    (
                        [
                            {"role": "system", "content": ""},
                        ]
                        + [
                            {
                                "role": "assistant",
                                "content": str(eg["multi_turns"][i - 1]["answer"]),
                            }
                        ]
                        if not disable_golden_context
                        else []
                    )
                    + [
                        {
                            "role": "user",
                            "content": follow_up_prompts_in_chat_template.format(
                                input=eg["multi_turns"][i]["input"],
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                ).replace(sys_prompt_with_generation_prompt, "")
                for i in range(1, len(eg["multi_turns"]))
            ]

        output = {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

        if data_name in ["scbench_summary_with_needles", "scbench_repoqa_and_kv"]:
            output["task"] = [gt["task"] for gt in eg["multi_turns"]]

        return output

    elif data_name == "scbench_mf":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        target = re.findall(r"The .+ is", input_)[0].lower()[:-3]
        prefix = f"What is {target}?"

        first_turn_prompt = template.format(
            prefix=prefix,
            context=context,
            input=input_,
        )

        follow_up_prompts = []
        for i in range(1, len(eg["multi_turns"])):
            target = re.findall(r"The .+ is", eg["multi_turns"][i]["input"])[0].lower()[
                :-3
            ]
            prefix = f"What is {target}?"
            follow_up_prompts.append(
                follow_up_template.format(
                    pre_ans=eg["multi_turns"][i - 1]["answer"]
                    if not disable_golden_context
                    else None,
                    prefix=prefix,
                    input=eg["multi_turns"][i]["input"],
                )
            )

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                tok.apply_chat_template(
                    (
                        [
                            {"role": "system", "content": ""},
                        ]
                        + [
                            {
                                "role": "assistant",
                                "content": str(eg["multi_turns"][i - 1]["answer"]),
                            }
                        ]
                        if not disable_golden_context
                        else []
                    )
                    + [
                        {
                            "role": "user",
                            "content": follow_up_prompts_in_chat_template.format(
                                prefix=prefix,
                                input=eg["multi_turns"][i]["input"],
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                ).replace(sys_prompt_with_generation_prompt, "")
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

    elif data_name == "scbench_summary":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            input=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                input=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                tok.apply_chat_template(
                    (
                        [
                            {"role": "system", "content": ""},
                        ]
                        + [
                            {
                                "role": "assistant",
                                "content": eg["multi_turns"][i - 1]["answer"],
                            }
                        ]
                        if not disable_golden_context
                        else []
                    )
                    + [
                        {
                            "role": "user",
                            "content": follow_up_prompts_in_chat_template.format(
                                input=eg["multi_turns"][i]["input"],
                            ),
                        },
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                ).replace(sys_prompt_with_generation_prompt, "")
                + "This paper"
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }


class GreedySearch:
    def __init__(self, model, tokenizer):
        model.eval()
        self.device = model.device
        self.model = model
        self.tokenizer = tokenizer
        self.past_kv = None
        self.add_eos_to_next_prompt = False

    def clear(self):
        self.past_kv = None
        gc.collect()
        torch.cuda.empty_cache()

    def _process_texts(self, input_text):
        model_inputs = {}
        input_ids = self.tokenizer.encode(input_text, add_special_tokens=False)

        # add eos to the beginning of the input_ids if self.add_eos_to_next_prompt is True
        if self.add_eos_to_next_prompt:
            input_ids = [self.tokenizer.eos_token_id] + input_ids
            self.add_eos_to_next_prompt = False

        model_inputs["input_ids"] = input_ids
        model_inputs["attention_mask"] = [1] * len(model_inputs["input_ids"])

        for key in model_inputs:
            model_inputs[key] = (
                torch.tensor(model_inputs[key]).int().unsqueeze(0).cuda()
            )

        return model_inputs

    def _make_first_turn(self, input_ids):
        model_inputs = {}
        model_inputs["input_ids"] = input_ids

        for key in model_inputs:
            model_inputs[key] = (
                torch.tensor(model_inputs[key]).int().unsqueeze(0).cuda()
            )

        return model_inputs

    def test_scdq(self, example, max_length=100):
        results = []
        for idx, prompt in enumerate(example["prompts"]):
            if isinstance(max_length, dict):
                max_length_per_turn = max_length[example["task"][idx - 1]]
            else:
                max_length_per_turn = max_length

            if idx == 0:
                model_inputs = self._make_first_turn(prompt)
            else:
                model_inputs = self._process_texts(prompt)
            input_ids = model_inputs["input_ids"]

            with torch.inference_mode():
                if idx == 0:
                    result = self._encode(input_ids, max_length=max_length_per_turn)
                else:
                    result = self._decode(
                        input_ids,
                        max_length=max_length_per_turn,
                        dense_prefix=True,
                        update_global_past_kv=False,
                    )

                    results.append(
                        self.tokenizer.decode(result[0, len(input_ids[0]) :])
                    )
            torch.cuda.empty_cache()
        self.clear()
        output = {"answers": results, "gt": example["ground_truth"]}

        if isinstance(max_length, dict):  # mixed task setting
            output["task"] = example["task"]

        return output

    def test(self, example, max_length=100, disable_golden_context=False):
        results = []
        # for idx, prompt in tqdm(enumerate(example['prompts']), total=len(example['prompts']), desc="Prompt"):
        for idx, prompt in enumerate(example["prompts"]):
            if isinstance(max_length, dict):
                max_length_per_turn = max_length[example["task"][idx]]
            else:
                max_length_per_turn = max_length

            if idx == 0:
                model_inputs = self._make_first_turn(prompt)
            else:
                model_inputs = self._process_texts(prompt)
            input_ids = model_inputs["input_ids"]

            with torch.inference_mode():
                if idx == 0:
                    result = self._decode(
                        input_ids,
                        max_length=max_length_per_turn,
                        disable_golden_context=disable_golden_context,
                    )
                else:
                    result = self._decode(
                        input_ids,
                        max_length=max_length_per_turn,
                        dense_prefix=True,
                        disable_golden_context=disable_golden_context,
                    )

            results.append(self.tokenizer.decode(result[0, len(input_ids[0]) :]))
            torch.cuda.empty_cache()
        self.clear()
        output = {"answers": results, "gt": example["ground_truth"]}

        if isinstance(max_length, dict):  # mixed task setting
            output["task"] = example["task"]

        return output

    def _encode(self, input_ids, max_length=None):
        if self.past_kv is None:
            past_key_values = self.model.prepare_inputs_for_generation(input_ids)[
                "past_key_values"
            ]
        else:
            past_key_values = self.past_kv

        out = self.model(
            input_ids=input_ids,
            # attention_mask=torch.ones_like(input_ids),
            use_cache=True,
            return_dict=True,
            past_key_values=past_key_values,
            logits_to_keep=1,
        )
        _, past_key_values = out.logits, out.past_key_values

        self.past_kv = past_key_values

    def _decode(
        self,
        input_ids,
        max_length=100,
        extra_end_token_ids=[],
        dense_prefix=False,
        update_global_past_kv=True,
        disable_golden_context=False,
    ):
        if input_ids.dim() == 1:
            input_ids = input_ids[None, :]
        input_ids = input_ids.cuda()
        assert input_ids.size(0) == 1
        end_token_ids = (
            extra_end_token_ids
            + [self.tokenizer.eos_token_id]
            + self.model.config.eos_token_id
        )
        logits = None
        if self.past_kv is None:
            model_inputs = {}
            self.model._prepare_cache_for_generation(
                GenerationConfig(), model_inputs, None, None, None, None
            )
            past_key_values = model_inputs["past_key_values"]
        else:
            past_key_values = self.past_kv

        if not update_global_past_kv:
            self.global_kv_update_mode(False)

        for i in range(max_length):
            if i == 0:  # prefilling
                out = self.model(
                    input_ids=input_ids,
                    use_cache=True,
                    return_dict=True,
                    past_key_values=past_key_values,
                    logits_to_keep=1,
                )
                logits, past_key_values = out.logits, out.past_key_values

            else:  # decoding
                if (
                    not disable_golden_context
                ):  # if use golden context, then decoding should not update global past_kv
                    self.global_kv_update_mode(False)
                out = self.model(
                    input_ids=input_ids[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                logits, past_key_values = out.logits, out.past_key_values

            logits = logits[:, -1, :]
            word = logits.argmax(dim=-1)
            if word.item() in end_token_ids or i == max_length:
                break

            input_ids = torch.cat(
                (input_ids, word.to(input_ids.device).view(1, 1)), dim=-1
            )

        if not update_global_past_kv or not disable_golden_context:
            self.global_kv_update_mode(True)
            past_key_values.clear_temp_kv_cache()

        self.past_kv = past_key_values
        # should see whether the last token is eos, if not tell self.test to add it to the next prompt
        if word.item() not in end_token_ids and disable_golden_context:
            self.add_eos_to_next_prompt = True
        return input_ids

    def global_kv_update_mode(self, mode):
        try:
            attn_class = self.model.model.layers[0].self_attn.__class__
        except:
            attn_class = self.model.transformer.encoder.layers[
                0
            ].self_attention.__class__
        self.model.apply(
            lambda m: setattr(m, "update_global_past_kv", mode)
            if isinstance(m, attn_class)
            else None
        )


def get_query_start(
    data_name,
    example,
    final_input_text,
    full_input_ids,
    input_ids,
    tokenizer,
):
    first_turn = example["multi_turns"][0]
    options = first_turn.get("options", ["", "", "", ""])
    query_text = multiturn_templates[data_name].split("{context}", 1)[1].format(
        input=first_turn["input"],
        question=first_turn["input"],
        OPTION_A=options[0],
        OPTION_B=options[1],
        OPTION_C=options[2],
        OPTION_D=options[3],
    ).rstrip()
    query_char_start = final_input_text.rfind(query_text)
    if query_char_start < 0:
        raise ValueError(f"SCBench query suffix not found: {data_name}")

    prefix_ids = tokenizer.encode(
        final_input_text[:query_char_start],
        add_special_tokens=True,
    )
    full_query_start = 0
    for full_token, prefix_token in zip(full_input_ids, prefix_ids):
        if full_token != prefix_token:
            break
        full_query_start += 1

    if len(input_ids) == len(full_input_ids):
        return full_query_start

    left_size = len(input_ids) // 2
    right_start = len(full_input_ids) - left_size
    return left_size + full_query_start - right_start
