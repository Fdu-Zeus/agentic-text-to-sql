# Copyright (c) Microsoft. All rights reserved.

# type: ignore

from copy import deepcopy

import ray
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from verl.workers.rollout.vllm_rollout.vllm_async_server import AsyncvLLMServer
from vllm.entrypoints.openai.protocol import ChatCompletionRequest, ErrorResponse

from agentlightning.instrumentation.vllm import ChatCompletionResponsePatched, instrument_vllm


def _unwrap_ray_remote(cls):
    if hasattr(cls, "__ray_actor_class__"):
        cls = cls.__ray_actor_class__
    return cls


@ray.remote(num_cpus=1)
class PatchedvLLMServer(_unwrap_ray_remote(AsyncvLLMServer)):

    def __init__(self, *args, **kwargs):
        instrument_vllm()
        super().__init__(*args, **kwargs)

        self.config = deepcopy(self.config)
        self.config.rollout.multi_turn.tool_config_path = "/dev/null"

    def _create_engine_config(self, engine_args):
        # The pinned VERL async path omits rollout.engine_kwargs.
        # Forward the bounded explicit KV cap before constructing worker config.
        extras = self.config.rollout.get("engine_kwargs", {}).get("vllm", {})
        kv_bytes = extras.get("kv_cache_memory_bytes")
        if kv_bytes is not None:
            kv_bytes = int(kv_bytes)
            if not 64 * 1024**2 <= kv_bytes <= 512 * 1024**2:
                raise ValueError("Explicit SQL KV cache must be between 64 and 512 MiB")
            engine_args.kv_cache_memory_bytes = kv_bytes
        config = super()._create_engine_config(engine_args)
        if kv_bytes is not None:
            if config.cache_config.kv_cache_memory_bytes != kv_bytes:
                raise RuntimeError("Explicit KV cache did not reach vLLM worker config")
            print(f"SQL explicit KV cache verified: {kv_bytes} bytes per engine", flush=True)
        return config

    async def chat_completion(self, raw_request: Request):
        """OpenAI-compatible HTTP endpoint.

        API reference: [OpenAI-compatible server documentation](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)
        """
        request_json = await raw_request.json()
        request = ChatCompletionRequest(**request_json)
        generator = await self.openai_serving_chat.create_chat_completion(request, raw_request)

        if isinstance(generator, ErrorResponse):
            return JSONResponse(content=generator.model_dump(), status_code=generator.code)
        if request.stream:
            return StreamingResponse(content=generator, media_type="text/event-stream")
        else:
            return JSONResponse(content=generator.model_dump())
