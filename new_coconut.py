# coconut.py - Adaptado para ser compatible con modelos cuantizados y LoRA
# Basado en el repositorio: https://github.com/facebookresearch/coconut

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from collections import namedtuple
from transformers.models.gpt2 import GPT2LMHeadModel
from transformers import PreTrainedModel # Importar para verificar tipo

Outputs = namedtuple("Outputs", ["loss", "inputs_embeds", "logits"])
MAX_N_LATENT = 8

class Coconut(nn.Module):
    """
    Envoltorio que modifica el comportamiento forward y generate de un modelo base.
    Ahora es compatible con modelos base cuantizados (4-bit) y potencialmente LoRA-ficados.
    """

    def __init__(
        self,
        base_causallm, # Este debe ser el modelo base (potencialmente cuantizado + LoRA)
        latent_token_id,
        start_latent_id,
        end_latent_id,
        eos_token_id,
    ):
        super(Coconut, self).__init__()
        self.gen_forward_cnt = 0
        self.base_causallm = base_causallm # El modelo base envuelto (base + LoRA)
        self.latent_token_id = latent_token_id
        self.eos_token_id = eos_token_id
        self.start_latent_id = start_latent_id
        self.end_latent_id = end_latent_id

        # Acceder a la capa de embeddings
        # Si base_causallm es un modelo PEFT (base + LoRA), la estructura puede cambiar ligeramente
        # PEFT suele añadir una capa .base_model que contiene el modelo original
        # Intentamos acceder a la capa de embeddings de la forma más robusta posible
        # El modelo base (Qwen3) no es GPT2, por lo que la condición original no aplica
        # Usamos el método genérico
        # Verificar si es un modelo PEFT (tiene base_model)
        if hasattr(self.base_causallm, 'base_model'):
             # Es un modelo PEFT, acceder a la capa de embeddings a través de base_model
             self.embedding = self.base_causallm.base_model.get_input_embeddings()
        else:
             # Es un modelo normal o cuantizado directamente
             self.embedding = self.base_causallm.get_input_embeddings()

        # Verificar que la capa de embeddings sea la correcta (útil para debugging)
        # print(f"Coconut: Embedding layer type: {type(self.embedding)}")


    def forward(self, input_ids, attention_mask, labels, position_ids, **kwargs):
        """
        Forward pass modificado para Coconut.
        """
        logits = []
        latent_indices = (input_ids == self.latent_token_id).nonzero()

        # Agrupar índices por batch
        latent_lists = [
            [idx[1].item() for idx in latent_indices if idx[0] == i]
            for i in range(input_ids.shape[0])
        ]
        max_n_latents = max([len(l) for l in latent_lists])

        next_compute_range = (0, input_ids.shape[1])
        inputs_embeds = self.embedding(input_ids)

        if max_n_latents > 0:
            next_compute_range = (0, latent_indices[:, 1].min().item())

        kv_cache = None

        for pass_idx in range(max_n_latents):
            if kv_cache is None: # Primer paso
                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[:, next_compute_range[0] : next_compute_range[1], :],
                    attention_mask=attention_mask[:, next_compute_range[0] : next_compute_range[1]],
                    position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
                    output_hidden_states=True,
                    **kwargs # Pasar kwargs adicionales (útil para cuantización)
                )
                hidden_states_offset = 0
            else: # Pasos subsiguientes con cache
                past_key_values = [
                    (k[:, :, : next_compute_range[0], :], v[:, :, : next_compute_range[0], :])
                    for k, v in kv_cache
                ]
                outputs = self.base_causallm(
                    inputs_embeds=inputs_embeds[:, next_compute_range[0] : next_compute_range[1], :],
                    attention_mask=attention_mask[:, : next_compute_range[1]], # Atención hasta la nueva posición
                    position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    **kwargs
                )
                hidden_states_offset = next_compute_range[0]

            logits.append(outputs.logits)

            # Preparar rango para el siguiente paso
            next_compute_range = (
                next_compute_range[1],
                (input_ids.shape[1] if pass_idx + 1 >= max_n_latents else next_compute_range[1] + 1),
            )

            hidden_states = outputs.hidden_states[-1]
            kv_cache = outputs.past_key_values

            # Inyectar estados ocultos en las posiciones de tokens latentes
            filling_indices = [
                (instance_idx, mask_list[pass_idx])
                for instance_idx, mask_list in enumerate(latent_lists)
                if len(mask_list) > pass_idx
            ]

            # Operación de reemplazo de embeddings
            for batch_idx, token_idx in filling_indices:
                inputs_embeds[batch_idx, token_idx, :] = hidden_states[
                    batch_idx, token_idx - 1 - hidden_states_offset, :
                ]

        # Paso final
        outputs = self.base_causallm(
            inputs_embeds=inputs_embeds[:, next_compute_range[0] : next_compute_range[1], :],
            attention_mask=attention_mask[:, : next_compute_range[1]],
            position_ids=position_ids[:, next_compute_range[0] : next_compute_range[1]],
            past_key_values=(
                [ (k[:, :, : next_compute_range[0], :], v[:, :, : next_compute_range[0], :]) for k, v in kv_cache ]
                if kv_cache else None
            ),
            output_hidden_states=True,
            **kwargs
        )

        logits.append(outputs.logits)
        self.gen_forward_cnt += max_n_latents + 1

        # Calcular pérdida
        logits_combined = torch.cat(logits, dim=-2)
        shift_logits = logits_combined[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return Outputs(loss=loss, inputs_embeds=inputs_embeds, logits=logits_combined)


    def generate(
        self,
        input_ids,
        attention_mask, # No se usa directamente aquí, pero se recibe
        max_new_tokens=16,
        output_embedding=False,
        synced_gpus=False,
        **kwargs
    ):
        """
        Generación modificada para Coconut.
        """
        self.gen_forward_cnt = 0
        assert input_ids.shape[0] == 1, "Coconut generate solo soporta batch_size == 1"

        tokens = input_ids[0].detach().tolist()

        # Simular un paso forward para obtener los embeddings iniciales y el primer logit
        labels_placeholder = input_ids.clone() # Placeholder
        position_ids_placeholder = torch.arange(
            0, input_ids.shape[1], dtype=torch.long, device=input_ids.device
        ).reshape(1, -1)

        forward_outputs = self.forward(
            input_ids, # input_ids
            attention_mask=torch.ones_like(input_ids, device=input_ids.device), # attention_mask (no se usa en Coconut.forward, pero se pasa)
            labels=labels_placeholder, # labels
            position_ids=position_ids_placeholder, # position_ids
        )
        inputs_embeds = forward_outputs.inputs_embeds

        next_token = torch.argmax(forward_outputs.logits[0, -1]).item()
        tokens.append(next_token)
        new_token_embed = self.embedding(torch.tensor(next_token, device=input_ids.device)).view(1, 1, -1)
        new_inputs_embeds = torch.cat((inputs_embeds, new_token_embed), dim=1)

        # Generar tokens restantes
        for _ in range(max_new_tokens - 1):
            # Llamada directa al modelo base (base + LoRA) sin la lógica de tokens latentes de Coconut.forward
            # Coconut.generate no debería inyectar tokens latentes durante la generación estándar,
            # solo debería usar su lógica si los tokens latentes están presentes en el input_ids inicial.
            # Si el input_ids inicial no tiene tokens latentes, este loop debería ser simple.
            # Sin embargo, Coconut.modify_forward_for_generation no existe en el código original.
            # La implementación original de generate en Coconut aplica la lógica completa de Coconut.forward.
            # Esto es problemático porque forward espera *tokens latentes* en el input_ids para activar su lógica.
            # Si se llama a generate con un input_ids que no contiene tokens latentes, Coconut.forward
            # se comporta como el modelo base, pero el loop aquí llama a base_causallm directamente,
            # lo cual es inconsistente con la lógica de forward.
            # Para mantener la consistencia y la lógica de Coconut durante la generación,
            # DEBEMOS llamar a self.forward o replicar su lógica aquí si los tokens latentes aparecen.
            # La implementación original en Coconut.generate es inconsistente con su forward.
            # La siguiente línea llama directamente al modelo base, lo cual ignora la lógica de Coconut.
            # outputs = self.base_causallm(inputs_embeds=new_inputs_embeds) # INCORRECTO para Coconut

            # Para ser fiel a Coconut, si el token generado es un token latente, la lógica de forward debería aplicarse.
            # Pero esto complica enormemente la generación.
            # La forma más simple y consistente es llamar a self.forward iterativamente si esperamos que Coconut
            # maneje tokens latentes *durante* la generación, lo cual es raro.
            # Lo más común es que Coconut maneje tokens latentes *en el input* y luego genere normalmente.
            # Supongamos que Coconut.generate *debería* comportarse como el modelo base una vez que
            # se ha procesado el input inicial (que puede contener tokens latentes).
            # Entonces, la lógica de inyección ocurre en el primer `self.forward` arriba.
            # Para la generación subsiguiente, llamamos al modelo base directamente, pero solo si
            # el token generado no es un token latente. Si lo es, necesitamos una lógica más compleja o
            # pre-procesar el input para inyectar los estados ocultos antes de la generación estándar.
            # Dado que el código original de Coconut.generate llama a base_causallm directamente,
            # lo haremos aquí también, asumiendo que la inyección ocurre en el input inicial.
            # ESTA ES UNA LIMITACIÓN/INTERPRETACIÓN del código original.
            # Si Coconut espera que tokens latentes aparezcan *durante* la generación, esta implementación es insuficiente.

            # --- OPCIÓN 1: Comportamiento simple (como el original, asumiendo inyección en input) ---
            outputs = self.base_causallm(inputs_embeds=new_inputs_embeds)
            self.gen_forward_cnt += 1
            next_token = torch.argmax(outputs.logits[0, -1]).item()
            if next_token == self.eos_token_id:
                break
            tokens.append(next_token)
            new_token_embed = self.embedding(torch.tensor(next_token, device=input_ids.device)).view(1, 1, -1)
            new_inputs_embeds = torch.cat((new_inputs_embeds, new_token_embed), dim=1)

            # --- OPCIÓN 2: Comportamiento complejo (si tokens latentes pueden aparecer durante generación) ---
            # if next_token == self.latent_token_id:
            #    # Lógica compleja para manejar token latente durante generación
            #    # Esto requeriría reestructurar significativamente generate()
            #    # y posiblemente almacenar estado intermedio del forward pass anterior.
            #    # No implementado aquí por complejidad.

        # Sincronizar pasos forward en DDP
        if synced_gpus:
            while self.gen_forward_cnt < max_new_tokens + MAX_N_LATENT:
                self.gen_forward_cnt += 1
                _ = self.base_causallm(inputs_embeds=new_inputs_embeds) # Paso ficticio

        result_tokens = torch.tensor(tokens).view(1, -1)
        if output_embedding:
            return result_tokens, new_inputs_embeds
        else:
            return result_tokens

    # Métodos auxiliares para mantener el estado de entrenamiento/evaluación
    def train(self, mode=True):
        super().train(mode)
        # Importante: entrenar también el modelo base (base + LoRA)
        self.base_causallm.train(mode)
        return self

    def eval(self):
        super().eval()
        # Importante: evaluar también el modelo base (base + LoRA)
        self.base_causallm.eval()
        return self
