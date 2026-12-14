"""Common codebook LLM construction, generation and checkpoint handling."""

from contextlib import contextmanager, nullcontext
from pathlib import Path


def attach_lora(model, lora_r, lora_alpha, lora_dropout):
    """Apply the same low-rank projections during SFT and GRPO."""
    from peft import LoraConfig, TaskType, get_peft_model

    model.model = get_peft_model(
        model.model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )


def build_codebook_model(
    model_cls,
    *,
    pretrained_path,
    checkpoint_path,
    num_codebooks,
    codebook_size,
    accelerator,
    logger,
    eval_only,
    use_lora,
    lora_r,
    lora_alpha,
    lora_dropout,
    attention_dropout=0.0,
    add_item_separator=False,
):
    """Load initial weights once. This does not restore optimizer or scheduler state."""
    adapter = bool(checkpoint_path and (Path(checkpoint_path) / "adapter_config.json").is_file())
    source = pretrained_path if adapter else (checkpoint_path or pretrained_path)
    logger.info("Initializing %s from %s", model_cls.__name__, source)
    model = model_cls(pretrained_path=source)
    if adapter and (Path(checkpoint_path) / "tokenizer_config.json").is_file():
        from transformers import AutoTokenizer

        model.tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

    if attention_dropout > 0:
        model.model.config.attention_dropout = attention_dropout
        for layer in model.model.model.layers:
            layer.self_attn.attention_dropout = attention_dropout

    model.add_codebook_tokens(num_codebooks=num_codebooks, codebook_size=codebook_size)
    if add_item_separator:
        model.add_item_sep_token()
    if adapter:
        from peft import PeftModel

        # A saved tokenizer may already contain all SID tokens, while the base
        # model still has its original embedding size.
        if model.model.get_input_embeddings().num_embeddings != len(model.tokenizer):
            model.model.resize_token_embeddings(len(model.tokenizer))
        model.model = PeftModel.from_pretrained(
            model.model,
            checkpoint_path,
            is_trainable=use_lora and not eval_only,
        )
        if not use_lora and not eval_only:
            model.model = model.model.merge_and_unload()
            model.model.requires_grad_(True)
    elif use_lora and not eval_only:
        attach_lora(model, lora_r, lora_alpha, lora_dropout)

    if eval_only:
        return model
    if use_lora:
        if accelerator.is_main_process:
            model.model.print_trainable_parameters()
        if hasattr(model.model, "enable_input_require_grads"):
            model.model.enable_input_require_grads()
        plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
        if plugin is not None:
            from peft.utils.other import fsdp_auto_wrap_policy

            plugin.auto_wrap_policy = fsdp_auto_wrap_policy(model.model)
    model.gradient_checkpointing_enable(use_reentrant=not use_lora)
    return model


@contextmanager
def generation_context(model):
    """Gather FSDP weights for decoding and always release them on exit."""
    import torch
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    sharded = any(isinstance(module, FSDP) for module in model.modules())
    params = (
        FSDP.summon_full_params(model, writeback=False, recurse=True) if sharded else nullcontext()
    )
    with params, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=sharded):
        yield


class TrainableSnapshot:
    """A CPU copy of each local trainable shard for validation-selected evaluation."""

    def __init__(self):
        self.tensors = {}

    @staticmethod
    def _parameters(model):
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                tensor = parameter.detach()
                # FSDP2 exposes DTensors. Only this rank's shard is needed here.
                yield name, tensor.to_local() if hasattr(tensor, "to_local") else tensor

    def capture(self, model):
        self.tensors.clear()
        self.tensors.update(
            (name, tensor.to(device="cpu", copy=True)) for name, tensor in self._parameters(model)
        )
        if not self.tensors:
            raise RuntimeError("no trainable parameters to snapshot for the selected LLM")

    def restore(self, model):
        parameters = dict(self._parameters(model))
        if not self.tensors or parameters.keys() != self.tensors.keys():
            raise RuntimeError("selected LLM parameters are missing or incompatible")
        for name, tensor in parameters.items():
            tensor.copy_(self.tensors[name])


def make_hf_checkpoint_callbacks(accelerator, save_dir_root, logger, fsdp_collective=False):
    """Save HF artifacts and keep the local trainable weights needed for one-shot test.

    A full state dict collected for export can be empty on non-main FSDP ranks.
    Snapshot the prepared model's parameters locally, then restore them in place
    before evaluation. Frozen LoRA base weights need no additional CPU copy.
    """
    directory = Path(save_dir_root)
    collective = (
        fsdp_collective
        or getattr(getattr(accelerator, "state", None), "fsdp_plugin", None) is not None
    )
    selected = TrainableSnapshot()

    def save_ckpt(tag, epoch, mdl, meta):
        target = directory / f"checkpoint_{tag}"
        if tag == "best":
            selected.capture(mdl)

        if accelerator.is_main_process:
            target.mkdir(parents=True, exist_ok=True)
        raw_model = accelerator.unwrap_model(mdl)
        if collective:
            accelerator.wait_for_everyone()
            raw_model.save_pretrained(
                str(target),
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save,
                state_dict=accelerator.get_state_dict(mdl),
            )
        elif accelerator.is_main_process:
            raw_model.save_pretrained(str(target))
        if accelerator.is_main_process:
            logger.info(
                "Saved %s at epoch %d, step %d to %s", tag, epoch, meta["global_step"], target
            )
        return target

    return save_ckpt, selected.restore
