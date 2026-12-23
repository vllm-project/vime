from pathlib import Path

from setuptools import find_namespace_packages, setup

INT4_PACKAGE = "vime.backends.megatron_utils.kernels.int4_qat"
ROOT = Path(__file__).resolve().parent


def _fetch_requirements(path):
    with open(ROOT / path, encoding="utf-8") as fd:
        lines = (raw.split("#", 1)[0].strip() for raw in fd)
        return [line for line in lines if line]


DEPS_REQUIRES = _fetch_requirements("requirements.txt")

DEPS_NPU_REQUIRES = [
    "accelerate",
    "anthropic",
    "blake3",
    "blobfile",
    "cloudpickle",
    "datasets==5.0.1",
    "e2b",
    "httpx[http2]",
    "mcp[cli]",
    "memray",
    "msgspec==0.22.0",
    "numba",
    "omegaconf",
    "openai",
    "openai-agents",
    "pillow",
    "pylatexenc",
    "pyyaml",
    "qwen_vl_utils",
    "ray[default]>=2.47.1,<=2.48.0",
    "safetensors",
    "straw-queue==0.1.6",
    "sunabako==0.1.2",
    "tensorboard",
    "transformers==5.19.0",
    "vllm-router>=0.1.15",
    "wandb==0.31.0",
    "xxhash",
    "zstandard",
]

setup(
    author="Vime Team",
    name="vime",
    version="0.4.0",
    description="LLM reinforcement learning with Megatron and vLLM",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/vllm-project/vime",
    packages=find_namespace_packages(
        include=["vime", "vime.*", "vime_plugins", "vime_plugins.*"],
        exclude=[INT4_PACKAGE, f"{INT4_PACKAGE}.*", "*.__pycache__"],
    ),
    include_package_data=True,
    install_requires=[],
    # "deps" is the default CUDA dependency set; "deps-npu" pins the tested NPU stack.
    extras_require={
        "deps": DEPS_REQUIRES,
        "deps-npu": DEPS_NPU_REQUIRES,
    },
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Environment :: GPU :: NVIDIA CUDA",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Distributed Computing",
    ],
)
