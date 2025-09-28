# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from collections import namedtuple
from transformers.models.gpt2 import GPT2LMHeadModel

Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits"])
Outputs_step = namedtuple("Outputs", ["loss", "inputs_embeds", "logits", "logits_save"])
MAX_N_LATENT = 8


class Coconut(nn.Module):

    def __init__(
        self,
        base_causallm,
        latent_token_id,
        start_latent_id,
        end_latent_id,
        eos_token_id,
        good_sample_llm,
        bad_sample_llm,
        lamda,
        learning_rate,
    ):

        super(Coconut, self).__init__()
        self.gen_forward_cnt = 0
        self.base_causallm = base_causallm
        self.latent_token_id = latent_token_id
        self.eos_token_id = eos_token_id
        self.start_latent_id = start_latent_id
        self.end_latent_id = end_latent_id
        self.good_sample_llm = good_sample_llm
        self.bad_sample_llm = bad_sample_llm
        self.lamda = lamda
        self.learning_rate = learning_rate

        # tested with GPT2 and Llama3
        if isinstance(self.base_causallm, GPT2LMHeadModel):
            self.embedding = self.base_causallm.transformer.get_input_embeddings()
        else:
            self.embedding = self.base_causallm.get_input_embeddings()

    def update_embedding(self, original_embedding):
        """
        输入:
            original_embedding: torch.Tensor, shape = (hidden_size,), requires_grad=True
        输出:
            updated_embedding: torch.Tensor, shape = (hidden_size,)
        功能:
            使用 good / bad 模型分别对该 embedding 做 forward，
            根据两者输出的差异构造梯度方向，并更新 embedding。
        """

        with torch.enable_grad():

            # ===== [1] 准备 embedding =====
            original_embedding = original_embedding.detach().clone().requires_grad_(True)  # (hidden_size,)
            input_embeds = original_embedding.view(1, 1, -1)  # (1, 1, hidden_size)

            # ===== [2] Forward =====
            good_outputs = self.good_sample_llm(inputs_embeds=input_embeds, return_dict=True, output_hidden_states=True)
            bad_outputs = self.bad_sample_llm(inputs_embeds=input_embeds, return_dict=True, output_hidden_states=True)

            # ===== [3] Hidden supervision =====
            good_hidden = good_outputs.hidden_states[-1][:, -1, :]  # (1, hidden_size)
            bad_hidden = bad_outputs.hidden_states[-1][:, -1, :]    # (1, hidden_size)

            # 注意这里 original_embedding 是 (hidden_size,)，需要 reshape 成 (1, hidden_size)
            emb = original_embedding.view(1, -1)

            loss = (
                torch.nn.functional.mse_loss(emb, good_hidden.detach()) -
                torch.nn.functional.mse_loss(emb, bad_hidden.detach())
            )

            # ===== [4] 求梯度并更新 =====
            grads = torch.autograd.grad(loss, original_embedding, retain_graph=False, create_graph=False)[0]
            # print('grads: ', grads)
            updated_embedding = original_embedding - self.learning_rate * grads

            return updated_embedding.detach()




    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):

        logits = []

        latent_indices = (
            input_ids == self.latent_token_id
        ).nonzero()  # (num_latent_tokens_in_the_batch, 2)

        latent_lists = [
            [idx[1].item() for idx in latent_indices if idx[0] == i]
            for i in range(input_ids.shape[0])
        ]  # bs, num_latent_tokens_in_the_instance (difference across the batch)

        max_n_latents = max([len(l) for l in latent_lists])
        # max_n_latents = 1
        # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # print('====================================================================================================================================================================================================================================================================')
        # print('max_n_latents: ', max_n_latents)
        # print('====================================================================================================================================================================================================================================================================')

        next_compute_range = (0, input_ids.shape[1])
        inputs_embeds = self.embedding(input_ids)

        if max_n_latents > 0:
            next_compute_range = (0, latent_indices[:, 1].min().item())
            # before the earliest latent token position

        kv_cache = None

        residual_latents = [torch.zeros(inputs_embeds.shape[-1], device=inputs_embeds.device) for _ in range(inputs_embeds.shape[0])]

        for pass_idx in range(max_n_latents):

            if kv_cache == None:
                # first forward pass
                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[
                        :, next_compute_range[0] : next_compute_range[1], :
                    ],
                    attention_mask=attention_mask[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    position_ids=position_ids[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    output_hidden_states=True,
                )
                hidden_states_offset = 0

            else:
                # extract kv cache to reuse
                past_key_values = [
                    (
                        k[:, :, : next_compute_range[0], :],
                        v[:, :, : next_compute_range[0], :],
                    )
                    for k, v in kv_cache
                ]

                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[
                        :, next_compute_range[0] : next_compute_range[1], :
                    ],
                    attention_mask=attention_mask[:, : next_compute_range[1]],
                    position_ids=position_ids[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                )

                hidden_states_offset = next_compute_range[0]
                # when we use kv_cache for the first k tokens
                # in `outputs.hidden_states`, [0, k) will be skipped
                # so we need to keep this offset to correctly use the last hidden states

            logits.append(outputs.logits)
            # print('outputs.logits.shape: ', outputs.logits.shape)

            next_compute_range = (
                next_compute_range[1],
                (
                    input_ids.shape[1]
                    if pass_idx + 1 >= max_n_latents
                    else next_compute_range[1] + 1
                ),
            )

            hidden_states = outputs.hidden_states[
                -1
            ]  # Get the last layer hidden states
            kv_cache = outputs.past_key_values

            # feedback the continuous thoughts to the input_embeds

            # first decide the positions to feedback
            filling_indices = [
                (instance_idx, mask_list[pass_idx])
                for instance_idx, mask_list in enumerate(latent_lists)
                if len(mask_list) > pass_idx
            ]

            # to avoid in-place operations
            # break down inputs_embeds (bs, len, hidden_size) into a list of list of 1-d tensors
            tensor_list = [
                [
                    inputs_embeds[batch_idx, pos, :]
                    for pos in range(inputs_embeds.shape[1])
                ]
                for batch_idx in range(inputs_embeds.shape[0])
            ]

            # replace some of them with continuous thoughts
            for idx_pair in filling_indices:
                batch_idx, token_idx = idx_pair

                # ====================================================================================================================================================================================================================================================================
                # # replace it with the preceding last hidden states
                # tensor_list[batch_idx][token_idx] = hidden_states[batch_idx, token_idx - 1 - hidden_states_offset, :]
                # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                # 获取当前 latent token embedding
                latent_embedding = hidden_states[batch_idx, token_idx - 1 - hidden_states_offset, :]
                # print('====================================================================================================================================================================================================================================================================')
                # print('latent_embedding: ', latent_embedding)
                # print('latent_embedding.shape: ', latent_embedding.shape)

                # 使用你的评估器（evaluator）进行更新
                updated_embedding = self.update_embedding(latent_embedding)
                # updated_embedding = latent_embedding

                # Res-style 累加前一步 latent
                if pass_idx > 0:
                    new_latent = 1/(1+self.lamda)*(updated_embedding + self.lamda*residual_latents[batch_idx])
                else:
                    new_latent = updated_embedding

                # 保存当前 latent，供下一个 step 使用
                residual_latents[batch_idx] = new_latent.detach()  # 避免梯度累积

                # 替换原来的 latent token embedding
                # new_latent = updated_embedding

                tensor_list[batch_idx][token_idx] = new_latent

                # ====================================================================================================================================================================================================================================================================


            # assemble the new inputs_embeds
            inputs_embeds = torch.stack(
                [
                    torch.stack(tensor_list[batch_idx])
                    for batch_idx in range(inputs_embeds.shape[0])
                ]
            )

        # final pass
        outputs = self.base_causallm(
            inputs_embeds=inputs_embeds[
                :, next_compute_range[0] : next_compute_range[1], :
            ],
            attention_mask=attention_mask[:, : next_compute_range[1]],
            position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
            past_key_values=(
                [
                    (
                        k[:, :, : next_compute_range[0], :],
                        v[:, :, : next_compute_range[0], :],
                    )
                    for k, v in kv_cache
                ]
                if kv_cache
                else None
            ),
            output_hidden_states=True,
        )

        logits.append(outputs.logits)
        # print('outputs.logits.shape: ', outputs.logits.shape)

        self.gen_forward_cnt += max_n_latents + 1

        logits = torch.cat(logits, dim=-2)
        # print('final_logits.shape: ', logits.shape)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )

        return Outputs(loss=loss, inputs_embeds=inputs_embeds, logits=logits)

    def train(self):
        self.base_causallm.train()

    def eval(self):
        self.base_causallm.eval()

    def generate(
        self,
        input_ids,
        attention_mask,  # attention_mask is not used
        max_new_tokens=16,
        output_embedding=False,
        synced_gpus=False,
        **kwargs
    ):

        self.gen_forward_cnt = 0

        assert input_ids.shape[0] == 1, "only support batch_size == 1 now"

        tokens = input_ids[0].detach().tolist()

        labels = input_ids.clone()  # placeholder. not used.
        outputs = self.forward(
            input_ids,
            torch.ones_like(input_ids, device=input_ids.device),
            labels,
            torch.arange(
                0, input_ids.shape[1], dtype=torch.long, device=input_ids.device
            ).reshape(1, -1),
        )
        inputs_embeds = outputs.inputs_embeds

        # get the first token using the current hidden state
        next_token = torch.argmax(outputs.logits[0, -1]).item()
        tokens.append(next_token)
        new_token_embed = self.embedding(
            torch.tensor(next_token, device=input_ids.device)
        ).view(1, 1, -1)
        new_inputs_embeds = torch.cat((inputs_embeds, new_token_embed), dim=1)

        # get other tokens
        for _ in range(max_new_tokens - 1):
            outputs = self.base_causallm(inputs_embeds=new_inputs_embeds)
            self.gen_forward_cnt += 1
            next_token = torch.argmax(outputs.logits[0, -1]).item()
            if next_token == self.eos_token_id:
                break
            tokens.append(next_token)
            new_token_embed = self.embedding(
                torch.tensor(next_token, device=input_ids.device)
            ).view(1, 1, -1)
            new_inputs_embeds = torch.cat((new_inputs_embeds, new_token_embed), dim=1)

        if synced_gpus:
            # in FSDP, the number of forward pass need to be the same across devices
            while (
                self.gen_forward_cnt < max_new_tokens + MAX_N_LATENT
            ):  # leave some room for latent tokens
                self.gen_forward_cnt += 1
                _ = self.base_causallm(inputs_embeds=new_inputs_embeds)

        if output_embedding:
            # for analysis purpose
            return torch.tensor(tokens).view(1, -1), new_inputs_embeds

        else:
            return torch.tensor(tokens).view(1, -1)
        

class Coconut_step(nn.Module):

    def __init__(
        self,
        base_causallm,
        latent_token_id,
        start_latent_id,
        end_latent_id,
        eos_token_id,
        good_sample_llm,
        bad_sample_llm,
        lamda,
        learning_rate,
    ):

        super(Coconut_step, self).__init__()
        self.gen_forward_cnt = 0
        self.base_causallm = base_causallm
        self.latent_token_id = latent_token_id
        self.eos_token_id = eos_token_id
        self.start_latent_id = start_latent_id
        self.end_latent_id = end_latent_id
        self.good_sample_llm = good_sample_llm
        self.bad_sample_llm = bad_sample_llm
        self.lamda = lamda
        self.learning_rate = learning_rate

        # tested with GPT2 and Llama3
        if isinstance(self.base_causallm, GPT2LMHeadModel):
            self.embedding = self.base_causallm.transformer.get_input_embeddings()
        else:
            self.embedding = self.base_causallm.get_input_embeddings()

    def update_embedding(self, original_embedding):
        """
        输入:
            original_embedding: torch.Tensor, shape = (hidden_size,), requires_grad=True
        输出:
            updated_embedding: torch.Tensor, shape = (hidden_size,)
        功能:
            使用 good / bad 模型分别对该 embedding 做 forward，
            根据两者输出的差异构造梯度方向，并更新 embedding。
        """

        with torch.enable_grad():

            # ===== [1] 准备 embedding =====
            original_embedding = original_embedding.detach().clone().requires_grad_(True)  # (hidden_size,)
            input_embeds = original_embedding.view(1, 1, -1)  # (1, 1, hidden_size)

            # ===== [2] Forward =====
            good_outputs = self.good_sample_llm(inputs_embeds=input_embeds, return_dict=True, output_hidden_states=True)
            bad_outputs = self.bad_sample_llm(inputs_embeds=input_embeds, return_dict=True, output_hidden_states=True)

            # ===== [3] Hidden supervision =====
            good_hidden = good_outputs.hidden_states[-1][:, -1, :]  # (1, hidden_size)
            bad_hidden = bad_outputs.hidden_states[-1][:, -1, :]    # (1, hidden_size)

            # 注意这里 original_embedding 是 (hidden_size,)，需要 reshape 成 (1, hidden_size)
            emb = original_embedding.view(1, -1)

            loss = (
                torch.nn.functional.mse_loss(emb, good_hidden.detach()) -
                torch.nn.functional.mse_loss(emb, bad_hidden.detach())
            )

            # ===== [4] 求梯度并更新 =====
            grads = torch.autograd.grad(loss, original_embedding, retain_graph=False, create_graph=False)[0]
            # print('grads: ', grads)
            updated_embedding = original_embedding - self.learning_rate * grads

            return updated_embedding.detach()




    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):

        logits = []

        step_wise_output = []

        latent_indices = (
            input_ids == self.latent_token_id
        ).nonzero()  # (num_latent_tokens_in_the_batch, 2)

        latent_lists = [
            [idx[1].item() for idx in latent_indices if idx[0] == i]
            for i in range(input_ids.shape[0])
        ]  # bs, num_latent_tokens_in_the_instance (difference across the batch)

        max_n_latents = max([len(l) for l in latent_lists])
        # max_n_latents = 1
        # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        # print('====================================================================================================================================================================================================================================================================')
        # print('max_n_latents: ', max_n_latents)
        # print('====================================================================================================================================================================================================================================================================')

        next_compute_range = (0, input_ids.shape[1])
        inputs_embeds = self.embedding(input_ids)

        if max_n_latents > 0:
            next_compute_range = (0, latent_indices[:, 1].min().item())
            # before the earliest latent token position

        kv_cache = None

        residual_latents = [torch.zeros(inputs_embeds.shape[-1], device=inputs_embeds.device) for _ in range(inputs_embeds.shape[0])]
        inputs_embeds_save = []

        for pass_idx in range(max_n_latents):

            if kv_cache == None:
                # first forward pass
                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[
                        :, next_compute_range[0] : next_compute_range[1], :
                    ],
                    attention_mask=attention_mask[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    position_ids=position_ids[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    output_hidden_states=True,
                )
                hidden_states_offset = 0

            else:
                # extract kv cache to reuse
                past_key_values = [
                    (
                        k[:, :, : next_compute_range[0], :],
                        v[:, :, : next_compute_range[0], :],
                    )
                    for k, v in kv_cache
                ]

                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[
                        :, next_compute_range[0] : next_compute_range[1], :
                    ],
                    attention_mask=attention_mask[:, : next_compute_range[1]],
                    position_ids=position_ids[
                        :, next_compute_range[0] : next_compute_range[1]
                    ],
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                )

                hidden_states_offset = next_compute_range[0]
                # when we use kv_cache for the first k tokens
                # in `outputs.hidden_states`, [0, k) will be skipped
                # so we need to keep this offset to correctly use the last hidden states

            logits.append(outputs.logits)
            # print('outputs.logits.shape: ', outputs.logits.shape)

            next_compute_range = (
                next_compute_range[1],
                (
                    input_ids.shape[1]
                    if pass_idx + 1 >= max_n_latents
                    else next_compute_range[1] + 1
                ),
            )

            hidden_states = outputs.hidden_states[
                -1
            ]  # Get the last layer hidden states
            kv_cache = outputs.past_key_values

            # feedback the continuous thoughts to the input_embeds

            # first decide the positions to feedback
            filling_indices = [
                (instance_idx, mask_list[pass_idx])
                for instance_idx, mask_list in enumerate(latent_lists)
                if len(mask_list) > pass_idx
            ]

            # to avoid in-place operations
            # break down inputs_embeds (bs, len, hidden_size) into a list of list of 1-d tensors
            tensor_list = [
                [
                    inputs_embeds[batch_idx, pos, :]
                    for pos in range(inputs_embeds.shape[1])
                ]
                for batch_idx in range(inputs_embeds.shape[0])
            ]

            # replace some of them with continuous thoughts
            for idx_pair in filling_indices:
                batch_idx, token_idx = idx_pair

                # ====================================================================================================================================================================================================================================================================
                # # replace it with the preceding last hidden states
                # tensor_list[batch_idx][token_idx] = hidden_states[batch_idx, token_idx - 1 - hidden_states_offset, :]
                # ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
                # 获取当前 latent token embedding
                latent_embedding = hidden_states[batch_idx, token_idx - 1 - hidden_states_offset, :]
                # print('====================================================================================================================================================================================================================================================================')
                # print('latent_embedding: ', latent_embedding)
                # print('latent_embedding.shape: ', latent_embedding.shape)

                # 使用你的评估器（evaluator）进行更新
                updated_embedding = self.update_embedding(latent_embedding)
                # updated_embedding = latent_embedding

                # Res-style 累加前一步 latent
                if pass_idx > 0:
                    new_latent = 1/(1+self.lamda)*(updated_embedding + self.lamda*residual_latents[batch_idx])
                else:
                    new_latent = updated_embedding

                # 保存当前 latent，供下一个 step 使用
                residual_latents[batch_idx] = new_latent.detach()  # 避免梯度累积

                # 替换原来的 latent token embedding
                # new_latent = updated_embedding

                tensor_list[batch_idx][token_idx] = new_latent

                # ====================================================================================================================================================================================================================================================================


            # assemble the new inputs_embeds
            inputs_embeds = torch.stack(
                [
                    torch.stack(tensor_list[batch_idx])
                    for batch_idx in range(inputs_embeds.shape[0])
                ]
            )

            inputs_embeds_save.append(inputs_embeds)

        # final pass
        outputs = self.base_causallm(
            inputs_embeds=inputs_embeds[
                :, next_compute_range[0] : next_compute_range[1], :
            ],
            attention_mask=attention_mask[:, : next_compute_range[1]],
            position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
            past_key_values=(
                [
                    (
                        k[:, :, : next_compute_range[0], :],
                        v[:, :, : next_compute_range[0], :],
                    )
                    for k, v in kv_cache
                ]
                if kv_cache
                else None
            ),
            output_hidden_states=True,
        )

        logits.append(outputs.logits)
        # print('outputs.logits.shape: ', outputs.logits.shape)

        self.gen_forward_cnt += max_n_latents + 1

        logits = torch.cat(logits, dim=-2)
        # print('final_logits.shape: ', logits.shape)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )

        logits_save = []
        for inputs_embeds_now in inputs_embeds_save:
            logits_now = []
            # final pass
            outputs = self.base_causallm(
                inputs_embeds=inputs_embeds_now[
                    :, next_compute_range[0] : next_compute_range[1], :
                ],
                attention_mask=attention_mask[:, : next_compute_range[1]],
                position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
                past_key_values=(
                    [
                        (
                            k[:, :, : next_compute_range[0], :],
                            v[:, :, : next_compute_range[0], :],
                        )
                        for k, v in kv_cache
                    ]
                    if kv_cache
                    else None
                ),
                output_hidden_states=True,
            )

            logits_now.append(outputs.logits)
            # print('outputs.logits.shape: ', outputs.logits.shape)

            self.gen_forward_cnt += max_n_latents + 1

            logits_now = torch.cat(logits_now, dim=-2)
            logits_save.append(logits_now)

        return Outputs_step(loss=loss, inputs_embeds=inputs_embeds, logits=logits, logits_save=logits_save)

    def train(self):
        self.base_causallm.train()

    def eval(self):
        self.base_causallm.eval()

    def generate(
        self,
        input_ids,
        attention_mask,  # attention_mask is not used
        max_new_tokens=16,
        output_embedding=False,
        synced_gpus=False,
        **kwargs
    ):

        self.gen_forward_cnt = 0

        assert input_ids.shape[0] == 1, "only support batch_size == 1 now"

        tokens = input_ids[0].detach().tolist()

        labels = input_ids.clone()  # placeholder. not used.
        outputs_first = self.forward(
            input_ids,
            torch.ones_like(input_ids, device=input_ids.device),
            labels,
            torch.arange(
                0, input_ids.shape[1], dtype=torch.long, device=input_ids.device
            ).reshape(1, -1),
        )
        inputs_embeds = outputs_first.inputs_embeds

        # get the first token using the current hidden state
        next_token = torch.argmax(outputs_first.logits[0, -1]).item()
        tokens.append(next_token)
        new_token_embed = self.embedding(
            torch.tensor(next_token, device=input_ids.device)
        ).view(1, 1, -1)
        new_inputs_embeds = torch.cat((inputs_embeds, new_token_embed), dim=1)

        # get other tokens
        for _ in range(max_new_tokens - 1):
            outputs = self.base_causallm(inputs_embeds=new_inputs_embeds)
            self.gen_forward_cnt += 1
            next_token = torch.argmax(outputs.logits[0, -1]).item()
            if next_token == self.eos_token_id:
                break
            tokens.append(next_token)
            new_token_embed = self.embedding(
                torch.tensor(next_token, device=input_ids.device)
            ).view(1, 1, -1)
            new_inputs_embeds = torch.cat((new_inputs_embeds, new_token_embed), dim=1)

        prob_save = []
        for logits_now in outputs_first.logits_save:
            prob_lsts = []
            tokens_now = input_ids[0].detach().tolist()
            # get the first token using the current hidden state
            next_token_now = torch.argmax(logits_now[0, -1]).item()

            topk_values, topk_indices = torch.topk(logits_now[0, -1], k=3, dim=-1)
            probs = torch.softmax(logits_now[0, -1], dim=-1)
            topk_probs = probs[topk_indices]
            step_info = [(token_id.item(), prob.item()) for token_id, prob in zip(topk_indices, topk_probs)]
            prob_lsts.append(step_info)

            tokens_now.append(next_token_now)
            new_token_embed_now = self.embedding(
                torch.tensor(next_token_now, device=input_ids.device)
            ).view(1, 1, -1)
            new_inputs_embeds_now = torch.cat((inputs_embeds, new_token_embed_now), dim=1)

            # get other tokens
            for _ in range(max_new_tokens - 1):
                outputs_now = self.base_causallm(inputs_embeds=new_inputs_embeds_now)
                next_token_now = torch.argmax(outputs_now.logits[0, -1]).item()

                topk_values, topk_indices = torch.topk(outputs_now.logits[0, -1], k=3, dim=-1)
                probs = torch.softmax(outputs_now.logits[0, -1], dim=-1)
                topk_probs = probs[topk_indices]
                step_info = [(token_id.item(), prob.item()) for token_id, prob in zip(topk_indices, topk_probs)]
                prob_lsts.append(step_info)

                if next_token_now == self.eos_token_id:
                    break
                tokens_now.append(next_token_now)
                new_token_embed_now = self.embedding(
                    torch.tensor(next_token_now, device=input_ids.device)
                ).view(1, 1, -1)
                new_inputs_embeds_now = torch.cat((new_inputs_embeds_now, new_token_embed_now), dim=1)
            prob_save.append(prob_lsts)
            

        if synced_gpus:
            # in FSDP, the number of forward pass need to be the same across devices
            while (
                self.gen_forward_cnt < max_new_tokens + MAX_N_LATENT
            ):  # leave some room for latent tokens
                self.gen_forward_cnt += 1
                _ = self.base_causallm(inputs_embeds=new_inputs_embeds)

        if output_embedding:
            # for analysis purpose
            return torch.tensor(tokens).view(1, -1), new_inputs_embeds, prob_save

        else:
            return torch.tensor(tokens).view(1, -1), prob_save
