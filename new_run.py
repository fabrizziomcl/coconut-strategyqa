# run.py - Adaptado para Coconut + Qwen3-0.6B + LoRA + 4-bit Quantization en T4 x2
# Basado en el repositorio: https://github.com/facebookresearch/coconut

import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import wandb
from tqdm import tqdm
from copy import copy
import os, sys
import yaml
import json
import gc
import argparse
import functools
from utils import Config, set_seed # Asumiendo que utils.py existe y tiene estas funciones
from coconut import Coconut
from dataset import (
    get_dataset,
    get_question_latent_dataset,
    get_cot_latent_dataset,
    MyCollator,
)

from tqdm import tqdm
from copy import copy
import itertools
import os, sys
import yaml
import json
import gc
import argparse
import functools
from utils import Config, set_seed


# --- Importar Coconut modificado ---
from new_coconut import Coconut # Este debe ser el Coconut modificado

# --- Función para inicializar el entorno distribuido ---
def init_distributed():
    """Inicializa el entorno distribuido si está disponible."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        return rank, world_size, local_rank
    else:
        # Ejecución en un solo dispositivo (GPU 0)
        rank = 0
        world_size = 1
        local_rank = 0
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank

# --- Función para configurar el modelo con LoRA y cuantización ---
def setup_model_with_lora_and_quantization(configs, rank):
    """Carga el modelo, aplica cuantización 4-bit y LoRA."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if configs.get('bf16', False) else torch.float16,
    )

    print(f"[Rank {rank}] Cargando modelo base '{configs.model_id}' con cuantización 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        configs.model_id,
        quantization_config=bnb_config,
        device_map={"": rank}, # Mapea a la GPU local
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if configs.get('bf16', False) else torch.float16,
    )

    # Preparar el modelo para entrenamiento con k-bit (requerido para cuantización)
    model = prepare_model_for_kbit_training(model)

    if configs.get('use_lora', False):
        print(f"[Rank {rank}] Aplicando LoRA...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=configs.get('lora_r', 16),
            lora_alpha=configs.get('lora_alpha', 32),
            lora_dropout=configs.get('lora_dropout', 0.1),
            target_modules=configs.get('lora_target_modules', ["q_proj", "v_proj"]),
        )
        model = get_peft_model(model, lora_config)
        if rank == 0:
            model.print_trainable_parameters() # Muestra cuántos parámetros se entrenan
    else:
        print(f"[Rank {rank}] LoRA no está habilitado. Continuando con modelo cuantizado sin LoRA.")

    return model

def main():
    parser = argparse.ArgumentParser(description="coconut")
    parser.add_argument("config_file")
    args = parser.parse_args()

    # --- INICIALIZACIÓN DISTRIBUIDA ---
    rank, world_size, local_rank = init_distributed()

    # Cargar la configuración
    with open(args.config_file) as f:
        config_dict = yaml.safe_load(f)

    if rank == 0:
        print("Config:", config_dict)

    configs = Config(config_dict)
    set_seed(configs.seed)
    save_dir = os.path.join(configs.save_path, configs.name)

    if not os.path.exists(save_dir) and rank == 0:
        os.makedirs(save_dir)

    # --- CARGA DE DATOS ---
    if rank == 0:
        raw_val_data = json.load(open(configs.val_path))
        question_val = [d["question"] for d in raw_val_data]
        answers_val = [d["answer"].replace(",", "").strip() for d in raw_val_data]
        cot_val = ["\n".join(d["steps"]) for d in raw_val_data]
    else:
        # Ranks > 0 pueden cargar datos localmente si es necesario para generación
        # Para este ejemplo, asumimos que los datos de validación se pueden cargar en cada rank
        raw_val_data = json.load(open(configs.val_path))
        question_val = [d["question"] for d in raw_val_data]
        answers_val = [d["answer"].replace(",", "").strip() for d in raw_val_data]
        cot_val = ["\n".join(d["steps"]) for d in raw_val_data]

    # --- TOKENIZER ---
    tokenizer = AutoTokenizer.from_pretrained(configs.model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens("<|start-latent|>")
    tokenizer.add_tokens("<|end-latent|>")
    tokenizer.add_tokens("<|latent|>")
    latent_id = tokenizer.convert_tokens_to_ids("<|latent|>")
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")

    # --- MODELO (Base + LoRA si aplica) ---
    model = setup_model_with_lora_and_quantization(configs, local_rank)

    # --- CARGA DE PESOS (si corresponde) ---
    loaded = False
    if configs.load_model_path != "None":
        print(f"[Rank {rank}] Cargando pesos desde {configs.load_model_path}...")
        try:
            # Intenta cargar como un checkpoint de PEFT (modelo base + LoRA)
            model.load_adapter(configs.load_model_path, adapter_name="default")
            print(f"[Rank {rank}] Cargados pesos del adaptador LoRA.")
            loaded = True
        except Exception as e1:
            print(f"[Rank {rank}] Error cargando adaptador PEFT: {e1}")
            try:
                # Si falla, intenta cargar como state_dict del modelo completo (base + LoRA)
                saved_weights = torch.load(
                    configs.load_model_path, map_location=torch.device(local_rank)
                )
                print(f"[Rank {rank}] Cargando state_dict...")
                load_result = model.load_state_dict(saved_weights, strict=True)
                print(f"[Rank {rank}] Load result: {load_result}")
                loaded = True
            except Exception as e2:
                print(f"[Rank {rank}] Error cargando state_dict completo: {e2}")
                raise ValueError(f"[Rank {rank}] No se pudo cargar el modelo desde {configs.load_model_path}")


    # --- COCONUT ---
    # Envuelve el modelo base (potencialmente LoRA-ficado) con Coconut
    # Coconut debe ser compatible con el modelo base envuelto por PEFT
    if configs.coconut:
        print(f"[Rank {rank}] Aplicando Coconut wrapper...")
        # Pasamos el modelo base (base + LoRA si se aplicó) a Coconut
        # Coconut ahora manejará este modelo envuelto
        model = Coconut(model, latent_id, start_id, end_id, tokenizer.eos_token_id)
        print(f"[Rank {rank}] Coconut wrapper aplicado.")


    # --- PARALELIZACIÓN ---
    if world_size > 1:
        print(f"[Rank {rank}] Usando DDP.")
        parallel_model = DDP(model, device_ids=[local_rank])
    else:
        print(f"[Rank {rank}] Usando modelo en dispositivo {local_rank}.")
        parallel_model = model

    # --- DATASETS Y DATALOADERS ---
    base_dataset_valid = get_dataset(
        configs.val_path, tokenizer, max_size=32 if configs.debug else 100000000
    )

    if not configs.only_eval:
        base_dataset_train = get_dataset(
            configs.train_path, tokenizer, max_size=5000 if configs.debug else 100000000
        )

    max_new_tokens = 64 if "gsm" in configs.val_path else 512

    # --- OPTIMIZADOR ---
    trainable_params = [p for p in parallel_model.parameters() if p.requires_grad]
    if rank == 0:
        print(f"Número total de parámetros entrenables: {sum(p.numel() for p in trainable_params)}")

    if configs.reset_optimizer:
        optimizer = None
    else:
        optimizer = optim.AdamW(
            trainable_params,
            lr=configs.lr,
            weight_decay=configs.weight_decay,
        )

    # --- WandB ---
    if not configs.debug and not configs.only_eval and rank == 0:
        wandb_run = wandb.init(project=configs.project, name=configs.name)
        wandb_run.config.update(configs, allow_val_change=True)
        text_table = wandb.Table(columns=["step", "text"])
    else:
        wandb_run = None

    # --- LOOP DE ENTRENAMIENTO ---
    best_acc = 0
    total_train_steps = 0
    collator = MyCollator(tokenizer, latent_id=latent_id, label_pad_token_id=-100)

    for epoch in range(configs.resume, configs.num_epochs):
        scheduled_stage = (
            0 if (configs.cot or configs.no_cot) else epoch // configs.epochs_per_stage
        )

        dataset_gen_val = get_question_latent_dataset(
            scheduled_stage,
            base_dataset_valid,
            configs,
            start_id,
            latent_id,
            end_id,
            no_special_marker=configs.cot or configs.no_cot or configs.no_thoughts,
        )

        valid_gen_dataloader = torch.utils.data.DataLoader(
            dataset_gen_val,
            num_workers=1,
            pin_memory=True,
            batch_size=1,
            collate_fn=collator,
            sampler=DistributedSampler(dataset_gen_val, shuffle=False) if world_size > 1 else None,
        )

        if not configs.only_eval:
            dataset_train = get_cot_latent_dataset(
                scheduled_stage,
                base_dataset_train,
                configs,
                start_id,
                latent_id,
                end_id,
                no_special_marker=configs.cot or configs.no_cot or configs.no_cot,
                shuffle=True,
            )

            train_dataloader = torch.utils.data.DataLoader(
                dataset_train,
                num_workers=1,
                shuffle=False,
                pin_memory=True,
                batch_size=configs.batch_size_training,
                collate_fn=collator,
                sampler=DistributedSampler(dataset_train, shuffle=True) if world_size > 1 else torch.utils.data.RandomSampler(dataset_train),
            )

            dataset_loss_val = get_cot_latent_dataset(
                scheduled_stage,
                base_dataset_valid,
                configs,
                start_id,
                latent_id,
                end_id,
                no_special_marker=configs.cot or configs.no_cot or configs.no_cot,
            )

            valid_loss_dataloader = torch.utils.data.DataLoader(
                dataset_loss_val,
                num_workers=1,
                shuffle=False,
                pin_memory=True,
                batch_size=configs.batch_size_training,
                collate_fn=collator,
                sampler=DistributedSampler(dataset_loss_val, shuffle=False) if world_size > 1 else None,
            )

            if configs.reset_optimizer:
                 if optimizer is not None:
                     del optimizer
                 trainable_params = [p for p in parallel_model.parameters() if p.requires_grad]
                 optimizer = optim.AdamW(
                     trainable_params,
                     lr=configs.lr,
                     weight_decay=configs.weight_decay,
                 )

            parallel_model.train()

            total_length = len(train_dataloader) // configs.gradient_accumulation_steps
            pbar = tqdm(
                colour="blue",
                desc=f"Training Epoch: {epoch+1}",
                total=total_length,
                dynamic_ncols=True,
                disable=rank != 0,
            )

            for step, batch in enumerate(train_dataloader):
                if step == 0 and wandb_run and rank == 0:
                    print("logging training data")
                    cur_bs = len(batch["input_ids"])
                    text_str = ""
                    for data_idx in range(min(cur_bs, 2)):
                        for token_idx in range(min(len(batch["input_ids"][data_idx]), 50)):
                            text_str += (
                                str(batch["input_ids"][data_idx][token_idx].item())
                                + " "
                                + str(batch["labels"][data_idx][token_idx].item())
                                + " "
                                + tokenizer.decode(batch["input_ids"][data_idx][token_idx])
                                + "\n"
                            )
                        text_str += "====" * 10 + "\n"
                    text_table.add_data(total_train_steps, text_str)
                    wandb_run.log({"data_table": copy(text_table)})

                total_train_steps += 1
                batch = {key: batch[key].to(local_rank) for key in batch.keys() if key != "idx"}

                outputs = parallel_model(**batch)
                loss = outputs.loss / configs.gradient_accumulation_steps
                loss.backward()

                if (step + 1) % configs.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                    optimizer.step()
                    optimizer.zero_grad()
                    pbar.update(1)

                if wandb_run and rank == 0:
                    log_dict = {
                        "train/epoch": epoch + 1,
                        "train/step": epoch * len(train_dataloader) + step,
                        "train/loss": loss.detach().float() * configs.gradient_accumulation_steps,
                    }
                    wandb_run.log(log_dict)

                pbar.set_description(
                    f"Training Epoch: {epoch+1}/{configs.num_epochs}, batch {step}/{len(train_dataloader)} "
                    f"(loss: {round(float(loss.detach().float() * configs.gradient_accumulation_steps), 4)})"
                )
            pbar.close()

            if world_size > 1:
                dist.barrier()

            # --- GUARDAR CHECKPOINT ---
            if (
                not configs.save_only_improve
                and not configs.debug
                and not configs.only_eval
            ):
                if rank == 0:
                    # Guardar el modelo PEFT (base + LoRA)
                    # Si Coconut modifica la estructura, puede ser necesario guardar el modelo completo
                    # Para PEFT, usamos save_pretrained
                    model_to_save = parallel_model.module if hasattr(parallel_model, 'module') else parallel_model
                    # Verificar si el modelo es un modelo PEFT (tiene el método save_pretrained de PEFT)
                    if hasattr(model_to_save, 'save_pretrained') and not configs.coconut: # Si Coconut está activo, puede interferir
                         model_to_save.save_pretrained(os.path.join(save_dir, f"checkpoint_{epoch + 1}"))
                         print(f"[Rank {rank}] Guardando checkpoint LoRA en {os.path.join(save_dir, f'checkpoint_{epoch + 1}')}")
                    else: # Guardar el modelo completo (base + LoRA + Coconut wrapper)
                         # En este caso, el save_pretrained de PEFT puede no capturar la lógica de Coconut
                         # Podría ser necesario guardar el state_dict del modelo completo
                         # O adaptar Coconut para que sea compatible con PEFT y pueda usar save_pretrained
                         # Por ahora, guardamos el state_dict del modelo envuelto
                         states = model_to_save.state_dict()
                         torch.save(states, os.path.join(save_dir, f"checkpoint_{epoch + 1}"))
                         print(f"[Rank {rank}] Guardando checkpoint completo (state_dict) en {os.path.join(save_dir, f'checkpoint_{epoch + 1}')}")
                if world_size > 1:
                    dist.barrier()
                gc.collect()
                torch.cuda.empty_cache()

            # --- VALIDACIÓN (Pérdida) ---
            total_loss = 0
            parallel_model.eval()
            with torch.no_grad():
                for step, batch in enumerate(valid_loss_dataloader):
                    batch = {key: batch[key].to(local_rank) for key in batch.keys() if key != "idx"}
                    outputs = parallel_model(**batch)
                    loss = outputs.loss
                    if world_size > 1:
                        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                        total_loss += loss.item() / world_size
                    else:
                        total_loss += loss.item()

                if wandb_run and rank == 0:
                    avg_val_loss = total_loss / len(valid_loss_dataloader)
                    log_dict = {"eval/loss": avg_val_loss}
                    wandb_run.log(log_dict)
                    print(f"[Rank {rank}] Eval Loss: {avg_val_loss}")

        # --- VALIDACIÓN (Generación) ---
        parallel_model.eval()
        pbar_val = tqdm(
            colour="green", desc=f"Validation Generation", total=len(valid_gen_dataloader), dynamic_ncols=True, disable=rank != 0
        )
        cor, cor_cot, total = torch.tensor(0, device=local_rank), torch.tensor(0, device=local_rank), torch.tensor(0, device=local_rank)

        with torch.no_grad():
            for idx, batch in enumerate(valid_gen_dataloader):
                test_idx = batch["idx"][0].cpu().item()

                batch_for_model = {
                    k: v.to(local_rank) for k, v in batch.items()
                    if v is not None and k not in ["idx", "position_ids"]
                }

                assert len(batch_for_model["input_ids"]) == 1

                answer = answers_val[test_idx]
                answer_cot = cot_val[test_idx]
                question = question_val[test_idx]

                total += 1

                model_to_generate = parallel_model.module if hasattr(parallel_model, 'module') else parallel_model
                outputs = model_to_generate.generate(
                    **batch_for_model,
                    max_new_tokens=max_new_tokens,
                    synced_gpus=(world_size > 1),
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

                text_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
                answer_output = text_output.split("#")[-1].replace(",", "").strip()
                cot_output = ("\n".join(text_output.split("\n")[1:])).split("#")[0].strip()

                if idx < 5 and rank == 0:
                    print(f"Question {test_idx}: Answer = '{answer}', CoT = '{answer_cot}'")
                    print(f"Full output: '{text_output}'")
                    print(f"Extracted Answer: '{answer_output}', CoT: '{cot_output}'")

                cor += (answer_output == answer)
                cor_cot += (cot_output == answer_cot)

                pbar_val.update(1)
                current_acc = float(cor) / float(total)
                pbar_val.set_description(f"Val Acc: {current_acc:.2f}")

        pbar_val.close()

        # --- REDUCIR RESULTADOS ENTRE RANKS ---
        if world_size > 1:
            dist.all_reduce(cor, op=dist.ReduceOp.SUM)
            dist.all_reduce(cor_cot, op=dist.ReduceOp.SUM)
            dist.all_reduce(total, op=dist.ReduceOp.SUM)

        # --- LOGEAR RESULTADOS ---
        cor_val = cor.item()
        cor_cot_val = cor_cot.item()
        total_val = total.item()

        if rank == 0:
            acc = cor_val / total_val if total_val > 0 else 0
            cot_em = cor_cot_val / total_val if total_val > 0 else 0
            print(f"Epoch {epoch + 1}: Accuracy = {cor_val}/{total_val} = {acc:.4f}")
            print(f"Epoch {epoch + 1}: CoT EM = {cor_cot_val}/{total_val} = {cot_em:.4f}")

            if wandb_run:
                wandb_run.log({"eval/acc": acc, "eval/cot_em": cot_em})

            # --- GUARDAR MEJOR CHECKPOINT ---
            if acc > best_acc and configs.save_only_improve and not configs.debug and not configs.only_eval:
                best_acc = acc
                if rank == 0:
                    model_to_save = parallel_model.module if hasattr(parallel_model, 'module') else parallel_model
                    if hasattr(model_to_save, 'save_pretrained') and not configs.coconut:
                         model_to_save.save_pretrained(os.path.join(save_dir, "best_checkpoint"))
                         print(f"[Rank {rank}] Guardando MEJOR checkpoint LoRA en {os.path.join(save_dir, 'best_checkpoint')}")
                    else:
                         states = model_to_save.state_dict()
                         torch.save(states, os.path.join(save_dir, "best_checkpoint"))
                         print(f"[Rank {rank}] Guardando MEJOR checkpoint completo (state_dict) en {os.path.join(save_dir, 'best_checkpoint')}")

        if world_size > 1:
            dist.barrier()

        if configs.only_eval:
            break

    if rank == 0 and wandb_run:
        wandb_run.finish()

    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
