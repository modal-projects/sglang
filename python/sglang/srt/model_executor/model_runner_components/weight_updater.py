from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple, Union

import torch

from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    get_model_loader,
    post_load_weights,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    get_pp_stage_load_group,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import (
    MultiprocessingSerializer,
    dynamic_import,
    get_available_gpu_memory,
    init_custom_process_group,
)
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.weight_sync.tensor_bucket import (
    FlattenedTensorBucket,
    FlattenedTensorMetadata,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def _unsupported_derived_weight_cache_error(
    model: Optional[torch.nn.Module] = None,
) -> Optional[str]:
    """Reject online weight updates that derived-weight caches cannot survive.

    Compensated mHC projections and HPC-Ops bf16xfp32 GEMM retain derived
    weight splits that in-place loader writes do not refresh. Model-owned
    caches can also declare this constraint via ``_derived_weight_cache_error``.
    Reject before writing weights to avoid serving stale cached values,
    including references retained by captured CUDA graphs. These constraints
    must be startup-determined and rank-uniform so all workers reject together.
    """
    if model is not None and any(
        getattr(module, "_hc_attn_tf32_parts", None) is not None
        or getattr(module, "_hc_ffn_tf32_parts", None) is not None
        or getattr(module, "_hc_attn_bf16_parts", None) is not None
        or getattr(module, "_hc_ffn_bf16_parts", None) is not None
        for module in model.modules()
    ):
        return (
            "Online weight updates are not supported while compensated mHC "
            "weight splits are active: captured CUDA graphs retain these derived "
            "weights. Restart with SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 to use "
            "online weight updates."
        )

    if model is not None:
        # Model-owned caches can publish the same rank-uniform constraint
        # without importing individual model implementations in the updater.
        for module in model.modules():
            reason = getattr(module, "_derived_weight_cache_error", None)
            if reason is not None:
                return reason
    from sglang.kernels.ops.gemm.bf16_fp32 import hpc_bf16xfp32_gemm_enabled

    if hpc_bf16xfp32_gemm_enabled():
        return (
            "Online weight updates are not supported while the HPC-Ops "
            "bf16xfp32 GEMM optimization is enabled: the cached weight "
            "split would keep serving the old weights."
        )
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class WeightUpdater:
    tp_rank: int
    device: str
    gpu_id: int
    model_config: ModelConfig
    custom_weight_loaders: dict
    get_model: Callable[[], Any]
    update_model_fields: Callable[..., None]
    recapture_cuda_graph: Callable[[], None]
    get_model_runner: Callable[[], ModelRunner]
    _model_update_group: dict = field(default_factory=dict)

    def init_weights_update_group(
        self,
        master_address,
        master_port,
        rank_offset,
        world_size,
        group_name,
        backend="nccl",
    ):
        """Initialize the Torch process group for model parameter updates.

        `_model_update_group` is used in the RLHF workflow, where rank
        0 is the actor model in the training engine, and the other ranks are
        the inference engine, which is used for rollout.

        In the RLHF workflow, the training engine updates the model
        weights/parameters online, and broadcasts them to the inference
        engine through the `_model_update_group` process group.
        """
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        assert group_name != "", "Group name cannot be empty"

        rank = rank_offset + self.tp_rank

        logger.info(
            f"init custom process group: master_address={master_address}, master_port={master_port}, "
            f"rank_offset={rank_offset}, rank={rank}, world_size={world_size}, group_name={group_name}, backend={backend}"
        )

        try:
            na = NetworkAddress(master_address, master_port)
            self._model_update_group[group_name] = init_custom_process_group(
                backend=backend,
                init_method=na.to_tcp(),
                world_size=world_size,
                rank=rank,
                group_name=group_name,
            )
            return True, "Succeeded to initialize custom process group."
        except Exception as e:
            message = f"Failed to initialize custom process group: {e}."
            logger.error(message)
            return False, message

    def destroy_weights_update_group(self, group_name):
        try:
            if group_name in self._model_update_group:
                pg = self._model_update_group.pop(group_name)
                torch.distributed.destroy_process_group(pg)
                return True, "Succeeded to destroy custom process group."
            else:
                return False, "The group to be destroyed does not exist."
        except Exception as e:
            message = f"Failed to destroy custom process group: {e}."
            logger.error(message)
            return False, message

    def _assert_weight_cache_inactive(self: WeightUpdater, op: str) -> None:
        """Reject weight mutations while the CUDA IPC weight cache is active:
        param.data is the daemon's master copy shared with every co-attached
        engine, so an in-place update would silently corrupt them all.
        """
        mode = get_model().weight_cache_mode
        if mode != "off":
            raise RuntimeError(
                f"[weight_cache] {op} is not supported while the weight cache is "
                f"active (--weight-cache-mode {mode}): model weights are shared "
                f"with the daemon via CUDA IPC, so mutating them in place would "
                f"corrupt the daemon's master copy and every co-attached engine. "
                f"Restart with --weight-cache-mode off to use this operation."
            )

    def _assert_direct_update_allowed(self, operation: str) -> None:
        """Reject direct writes while an inactive rank image owns the weights."""
        self._assert_weight_cache_inactive(operation)
        if getattr(self.get_model_runner(), "rank_weight_stager", None) is not None:
            raise RuntimeError(
                f"{operation} is unavailable while rank weight staging is active: "
                "an out-of-band mutation would make its canonical checkpoint "
                "and prepared image stale"
            )

    def update_weights_from_disk(
        self: WeightUpdater,
        model_path: str,
        load_format: str,
        weight_name_filter: Optional[Callable[[str], bool]] = None,
        recapture_cuda_graph: bool = False,
    ) -> tuple[bool, str]:
        """Update engine weights in-place from the disk."""
        self._assert_direct_update_allowed("update_weights_from_disk")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        logger.info(
            f"Update engine weights online from disk begin. "
            f"avail mem={get_available_gpu_memory(self.device, self.gpu_id, empty_cache=False):.2f} GB"
        )

        target_device = torch.device(self.device)
        model = self.get_model()
        runner = self.get_model_runner()
        original_model_path = self.model_config.model_path
        original_load_config = runner.load_config

        if (
            weight_name_filter is not None
            and self.model_config.quantization is not None
        ):
            return False, (
                "weight_name_filter is not supported for quantized models: "
                "post-load processing requires every checkpoint-facing weight."
            )

        self.model_config.model_path = model_path
        load_config = replace(
            original_load_config,
            load_format=load_format,
            load_group=get_pp_stage_load_group(),
        )

        try:
            loader = get_model_loader(load_config, self.model_config)
        except Exception as e:
            self.model_config.model_path = original_model_path
            return False, f"Failed to get model loader: {e}."
        if not isinstance(loader, DefaultModelLoader):
            self.model_config.model_path = original_model_path
            return False, f"Failed to get model loader: {loader}."

        def load_checkpoint(
            active_loader: DefaultModelLoader,
            weight_filter: Optional[Callable[[str], bool]],
        ) -> None:
            # A half held by an earlier load (a failed one, say) must not pair
            # with this load's other half.
            _discard_pending_weight_halves(model)
            active_loader.restore_weights_before_loading(model, target_device)
            weights = active_loader._get_all_weights(self.model_config, model)
            if weight_filter is not None:
                weights = (
                    (name, weight) for name, weight in weights if weight_filter(name)
                )
            active_loader.load_weights_and_postprocess(model, weights, target_device)

        def rollback() -> None:
            self.model_config.model_path = original_model_path
            original_loader = get_model_loader(original_load_config, self.model_config)
            if not isinstance(original_loader, DefaultModelLoader):
                raise TypeError(
                    "Original model loader does not support in-place rollback: "
                    f"{original_loader}."
                )
            load_checkpoint(original_loader, None)

        with set_default_torch_dtype(self.model_config.dtype):
            try:
                load_checkpoint(loader, weight_name_filter)
            except Exception as load_error:
                gc.collect()
                if os.path.realpath(original_model_path) == os.path.realpath(
                    model_path
                ):
                    raise RuntimeError(
                        "Weight reload failed after mutating the active checkpoint "
                        "path; terminating the engine because the previous weights "
                        f"are unavailable for rollback. Reload error: {load_error}."
                    ) from load_error
                try:
                    rollback()
                except Exception as rollback_error:
                    logger.exception("Failed to roll back model weights")
                    raise RuntimeError(
                        "Weight reload and rollback both failed; terminating the "
                        "engine to avoid serving a partially updated model. "
                        f"Reload error: {load_error}. "
                        f"Rollback error: {rollback_error}."
                    ) from rollback_error
                return False, (
                    f"Failed to update weights: {load_error}. "
                    "Rolled back to the original weights."
                )

        self.update_model_fields(
            model,
            model_path=model_path,
            load_format=load_format,
            load_config=load_config,
        )

        if recapture_cuda_graph and (
            self.device == "cuda"
            or self.device == "musa"
            or (
                current_platform.is_out_of_tree()
                and current_platform.capabilities.graph_capture
            )
        ):
            self.recapture_cuda_graph()

        logger.info("Update weights end.")
        return True, "Succeeded to update model weights."

    @torch.no_grad()
    def initialize_rank_weight_stager(
        self,
        *,
        checkpoint_dir: str,
        version: int,
        host_group: torch.distributed.ProcessGroup | None,
        max_compile_group_bytes: int,
        canonical_checkpoint_dir: str | None,
    ) -> dict[str, Any]:
        """Create the inactive host image from the currently served checkpoint."""

        runner = self.get_model_runner()
        if self.device != "cuda":
            raise RuntimeError("rank weight staging requires a CUDA model runner")
        if runner.is_draft_worker:
            raise RuntimeError(
                "rank weight staging must be initialized on the target model runner"
            )
        if runner.rank_weight_stager is not None:
            raise RuntimeError("rank weight staging is already initialized")
        if os.path.realpath(checkpoint_dir) != os.path.realpath(
            self.model_config.model_path
        ):
            raise ValueError(
                "the staging base must be the checkpoint that produced the "
                "currently served model"
            )
        self._assert_direct_update_allowed("initialize_rank_weight_stager")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            raise RuntimeError(error)

        stager = None
        try:
            # Lazy import: RankWeightStager pulls in optional zstandard.
            from sglang.srt.weight_sync.rank_weight_stager import RankWeightStager

            with torch.cuda.device(self.gpu_id):
                stager = RankWeightStager(
                    self.get_model(),
                    max_compile_group_bytes=max_compile_group_bytes,
                    host_group=host_group,
                    canonical_checkpoint_dir=canonical_checkpoint_dir,
                )
                stats = stager.initialize(checkpoint_dir, version=version)
        except Exception:
            if stager is not None:
                stager.close()
            raise
        runner.rank_weight_stager = stager
        return stats

    @torch.no_grad()
    def stage_rank_weight_update(
        self,
        *,
        checkpoint_source_dir: str,
        target_version: int,
    ) -> dict[str, Any]:
        stager = self.get_model_runner().rank_weight_stager
        if stager is None:
            raise RuntimeError("rank weight staging is not initialized")
        with torch.cuda.device(self.gpu_id):
            return stager.stage(
                checkpoint_source_dir=checkpoint_source_dir,
                target_version=target_version,
            )

    def validate_rank_weight_commit(self, target_version: int) -> None:
        stager = self.get_model_runner().rank_weight_stager
        if stager is None:
            raise RuntimeError("rank weight staging is not initialized")
        stager.validate_commit(target_version)

    @torch.no_grad()
    def commit_rank_weight_update(self, target_version: int) -> dict[str, Any]:
        stager = self.get_model_runner().rank_weight_stager
        if stager is None:
            raise RuntimeError("rank weight staging is not initialized")
        with torch.cuda.device(self.gpu_id):
            torch.cuda.synchronize(self.gpu_id)
            return stager.commit(target_version)

    def discard_prepared_rank_weights(self, reason: str) -> None:
        stager = self.get_model_runner().rank_weight_stager
        if stager is not None:
            stager.discard_prepared(reason)

    def close_rank_weight_stager(self) -> None:
        runner = self.get_model_runner()
        stager = runner.rank_weight_stager
        runner.rank_weight_stager = None
        if stager is not None:
            stager.close()

    def receive_weights_from_distributed(
        self: WeightUpdater,
        *,
        names,
        dtypes,
        shapes,
        group_name,
        load_format: Optional[str] = None,
    ):
        """Receive one broadcast without loading it; only the target runner joined the group."""
        assert group_name in self._model_update_group, (
            f"Group {group_name} not in {list(self._model_update_group.keys())}. "
            "Please call `init_weights_update_group` first."
        )

        if load_format == "flattened_bucket":
            return self._receive_bucketed_weights_from_distributed(
                names=names, dtypes=dtypes, shapes=shapes, group_name=group_name
            )

        weights = []
        handles = []
        for name, dtype, shape in zip(names, dtypes, shapes):
            target_dtype = (
                dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
            )
            weight = torch.empty(shape, dtype=target_dtype, device=self.device)
            handles.append(
                torch.distributed.broadcast(
                    weight,
                    src=0,
                    group=self._model_update_group[group_name],
                    async_op=True,
                )
            )
            weights.append((name, weight))
        for handle in handles:
            handle.wait()
        return weights

    def _receive_bucketed_weights_from_distributed(
        self: WeightUpdater, *, names, dtypes, shapes, group_name
    ):
        bucket = FlattenedTensorBucket.empty(names, dtypes, shapes, self.device)
        flattened_tensor = bucket.get_flattened_tensor()
        torch.distributed.broadcast(
            flattened_tensor,
            src=0,
            group=self._model_update_group[group_name],
        )
        return bucket.reconstruct_tensors()

    def begin_weight_update(self: WeightUpdater) -> None:
        self._assert_direct_update_allowed("begin_weight_update")
        model = self.get_model()
        error = _unsupported_derived_weight_cache_error(model)
        if error is not None:
            raise RuntimeError(error)
        DefaultModelLoader.restore_weights_before_loading(
            model, torch.device(self.device)
        )
        # A load outside a session (startup, update from disk) may have left a
        # half that would otherwise pair with this session's other half.
        _discard_pending_weight_halves(model)

    def end_weight_update(self: WeightUpdater, *, run_post_load: bool) -> Optional[str]:
        """Finish the session; return why the update is incomplete, or None."""
        self._assert_direct_update_allowed("end_weight_update")
        model = self.get_model()
        if run_post_load:
            post_load_weights(model)
        DefaultModelLoader.postprocess_weights(model, torch.device(self.device))
        return _unpaired_weight_halves_error(model)

    def load_weights_from_distributed(
        self: WeightUpdater, named_tensors: List[Tuple[str, torch.Tensor]]
    ) -> Tuple[bool, str]:
        self._assert_direct_update_allowed("update_weights_from_distributed")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error
        try:
            self.get_model().load_weights(named_tensors)
        except Exception as e:
            error_msg = (
                f"Failed to update parameter online: {e}. "
                f"The full weights of the ModelRunner are partially updated. "
                f"Please discard the whole weights."
            )
            logger.error(error_msg)
            return False, error_msg
        return True, "Succeeded to update parameter online."

    def update_weights_from_tensor(
        self: WeightUpdater,
        named_tensors: List[Tuple[str, Union[torch.Tensor, LocalSerializedTensor]]],
        load_format: Optional[str] = None,
    ):
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        monkey_patch_torch_reductions()
        self._assert_direct_update_allowed("update_weights_from_tensor")
        if load_format == "flattened_bucket":
            # Handle flattened bucket format
            return self._update_weights_from_flattened_bucket(
                flattened_tensor_bucket_dict=named_tensors
            )

        # We need to get device after patch otherwise the device would be wrong
        device_module = torch.get_device_module(self.device)
        infered_device = device_module.current_device()

        # The payload lists one entry per deployment TP rank. An
        # attention-owning draft records its narrowed rank at init, so read the
        # deployment rank here, on the scheduler thread outside any draft scope.
        tp_rank = get_parallel().tp_rank
        named_tensors = [
            (name, _unwrap_tensor(tensor, tp_rank=tp_rank, device=infered_device))
            for name, tensor in named_tensors
        ]
        if load_format == "direct":
            _model_load_weights_direct(self.get_model(), named_tensors)
        elif load_format in self.custom_weight_loaders:
            custom_loader = dynamic_import(load_format)
            custom_loader(self.get_model(), named_tensors)
        elif load_format is None:
            self.get_model().load_weights(named_tensors)
        else:
            raise NotImplementedError(f"Unknown load_format={load_format}")
        return True, "Success"

    def _update_weights_from_flattened_bucket(
        self: WeightUpdater,
        flattened_tensor_bucket_dict,
    ):
        """Handle flattened bucket format for weight updates"""
        flattened_tensor = flattened_tensor_bucket_dict["flattened_tensor"]
        metadata = flattened_tensor_bucket_dict["metadata"]

        # Convert metadata dict to our format
        converted_metadata = []
        for meta in metadata:
            converted_meta = FlattenedTensorMetadata(
                name=meta.name,
                shape=meta.shape,
                dtype=meta.dtype,
                start_idx=meta.start_idx,
                end_idx=meta.end_idx,
                numel=meta.numel,
            )
            converted_metadata.append(converted_meta)

        # Create bucket and reconstruct tensors
        bucket = FlattenedTensorBucket(
            flattened_tensor=flattened_tensor, metadata=converted_metadata
        )
        reconstructed_tensors = bucket.reconstruct_tensors()

        # Load the reconstructed tensors using the standard method
        self.get_model().load_weights(reconstructed_tensors)

        return True, "Success"

    def update_weights_from_ipc(self: WeightUpdater, recv_req):
        """Update weights from IPC for checkpoint-engine integration."""
        self._assert_direct_update_allowed("update_weights_from_ipc")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        try:
            from sglang.srt.checkpoint_engine.checkpoint_engine_worker import (
                SGLangCheckpointEngineWorkerExtensionImpl,
            )

            # An IPC update loads its buckets in several load_weights calls with
            # no session around them: drop halves held from before, and log any
            # left after.
            _discard_pending_weight_halves(self.get_model())
            # Create a worker extension that integrates with SGLang's model
            worker = SGLangCheckpointEngineWorkerExtensionImpl(self.get_model_runner())
            worker.update_weights_from_ipc(recv_req.zmq_handles)
            error = _unpaired_weight_halves_error(self.get_model())
            if error is not None:
                logger.error(error)
            return True, "IPC weight update completed successfully"
        except ImportError as e:
            return False, f"IPC weight update failed: ImportError {e}"
        except Exception as e:
            logger.error(f"IPC weight update failed: {e}")
            return False, str(e)


def _discard_pending_weight_halves(model: torch.nn.Module) -> List[str]:
    """Loaders that fuse several checkpoint tensors into one param hold a half
    until its pair arrives, possibly in a later load_weights call. A wrapper
    model (a VLM, say) holds such a loader as a submodule."""
    return [
        name
        for module in model.modules()
        if hasattr(module, "discard_pending_weight_halves")
        for name in module.discard_pending_weight_halves()
    ]


def _unpaired_weight_halves_error(model: torch.nn.Module) -> Optional[str]:
    """Drop the halves still waiting for their pair; say which, if any."""
    pending = _discard_pending_weight_halves(model)
    if not pending:
        return None
    shown = ", ".join(pending[:8]) + (", ..." if len(pending) > 8 else "")
    return (
        f"The update sent only one half of {len(pending)} fused weights, "
        f"so their params keep the old values: {shown}"
    )


def _model_load_weights_direct(model, named_tensors: List[Tuple[str, torch.Tensor]]):
    params_dict = dict(model.named_parameters())
    for name, tensor in named_tensors:
        default_weight_loader(params_dict[name], tensor)


def _unwrap_tensor(tensor, tp_rank, device):
    if isinstance(tensor, LocalSerializedTensor):
        tensor = tensor.get(tp_rank)
    return tensor.to(device)


def unwrap_local_serialized_tensors(named_tensors, device: str):
    if not any(isinstance(t, LocalSerializedTensor) for _, t in named_tensors):
        return named_tensors
    monkey_patch_torch_reductions()
    tp_rank = get_parallel().tp_rank
    current_device = torch.get_device_module(device).current_device()
    return [
        (name, _unwrap_tensor(tensor, tp_rank=tp_rank, device=current_device))
        for name, tensor in named_tensors
    ]


@dataclass
class LocalSerializedTensor:
    """torch.Tensor that gets serialized by MultiprocessingSerializer (which only serializes a pointer and not the data).
    The i-th element in the list corresponds to i-th rank's GPU."""

    values: List[bytes]

    def get(self, rank: int):
        return MultiprocessingSerializer.deserialize(self.values[rank])
