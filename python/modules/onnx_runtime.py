import logging
import os
from typing import Optional

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

VALID_PROVIDERS = {"auto", "tensorrt", "cuda", "cpu"}


class OnnxRuntimeSession:
    """Wrapper class for ONNX Runtime session."""

    def __init__(
        self,
        model_path: str,
        device: str = "gpu",
        provider: str = "auto",
        trt_cache_path: Optional[str] = None,
    ):
        try:
            self.provider_filter = provider.lower() if provider else "auto"
            if self.provider_filter not in VALID_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider '{provider}'. "
                    "Expected 'auto', 'tensorrt', 'cuda', or 'cpu'."
                )
            self.trt_cache_path = trt_cache_path

            providers = self._get_best_providers(device, self.provider_filter, trt_cache_path)
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                model_path, sess_options=sess_options, providers=providers
            )
            self.input_info = self.session.get_inputs()[0]
            self.input_name = self.input_info.name
            self.input_shape = self.input_info.shape
            self.input_dtype = self._ort_type_to_numpy_dtype(self.input_info.type)

            active_providers = self.session.get_providers()
            self.active_provider = active_providers[0] if active_providers else "CPUExecutionProvider"
            outputs = self.session.get_outputs()
            self.output_names = [output.name for output in outputs]

            if "TensorrtExecutionProvider" in active_providers or "CUDAExecutionProvider" in active_providers:
                warmup_shape = [
                    dim if isinstance(dim, int) and dim > 0 else 1
                    for dim in self.input_shape
                ]
                if len(warmup_shape) == 4 and warmup_shape[2] > 1 and warmup_shape[3] > 1:
                    dummy_input = np.zeros(warmup_shape, dtype=self.input_dtype)
                    self.session.run(None, {self.input_name: dummy_input})
        except Exception as e:
            logger.error("Failed to load model '%s' on %s: %s", model_path, device, e)
            raise

    @staticmethod
    def _ort_type_to_numpy_dtype(ort_type: str) -> np.dtype:
        mapping = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
            "tensor(double)": np.float64,
            "tensor(int8)": np.int8,
            "tensor(int16)": np.int16,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            "tensor(uint8)": np.uint8,
        }
        return np.dtype(mapping.get(ort_type, np.float32))

    def _get_best_providers(
        self,
        device: str = "gpu",
        provider_filter: str = "auto",
        trt_cache_path: Optional[str] = None,
    ) -> list:
        device_norm = device.lower()
        if device_norm not in {"gpu", "cpu"}:
            raise ValueError(f"Unsupported device '{device}'. Expected 'gpu' or 'cpu'.")

        available = ort.get_available_providers()
        providers: list = []

        if device_norm == "gpu" and provider_filter != "cpu":
            if provider_filter in {"auto", "tensorrt"} and "TensorrtExecutionProvider" in available:
                if trt_cache_path:
                    os.makedirs(trt_cache_path, exist_ok=True)
                    providers.append(
                        (
                            "TensorrtExecutionProvider",
                            {
                                "trt_fp16_enable": True,
                                "trt_engine_cache_enable": True,
                                "trt_engine_cache_path": trt_cache_path,
                            },
                        )
                    )
                else:
                    providers.append("TensorrtExecutionProvider")
            if provider_filter in {"auto", "cuda"} and "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")

        providers.append("CPUExecutionProvider")
        return providers

    def run(self, input_data: np.ndarray) -> list[np.ndarray]:
        if input_data.dtype != self.input_dtype:
            input_data = input_data.astype(self.input_dtype)
        return self.session.run(None, {self.input_name: input_data})

    def get_input_shape(self) -> list:
        return self.input_shape

    def get_input_name(self) -> str:
        return self.input_name

    def get_output_names(self) -> list[str]:
        return list(self.output_names)

    def get_active_provider(self) -> str:
        return self.active_provider

    def get_inputs(self) -> list:
        return self.session.get_inputs()
