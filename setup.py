from setuptools import find_namespace_packages, setup

INT4_PACKAGE = "vime.backends.megatron_utils.kernels.int4_qat"


def _fetch_requirements(path):
    with open(path) as fd:
        return [r.strip() for r in fd.readlines() if r.strip() and not r.startswith("#")]


setup(
    author="Vime Team",
    name="vime",
    version="0.4.0",
    description="LLM reinforcement learning with Megatron and vLLM",
    long_description=(
        "Vime is a reinforcement learning framework for training large language models. "
        "It uses Megatron for training and vLLM for rollouts.\n\n"
        "This package provides the `vime` and `vime_plugins` Python modules. "
        "See the [quick start](https://docs.vllm.ai/projects/vime/en/latest/get_started/quick_start.html) "
        "for the training environment and the [repository](https://github.com/vllm-project/vime) "
        "for training scripts and examples."
    ),
    long_description_content_type="text/markdown",
    url="https://github.com/vllm-project/vime",
    # Some plugin and kernel directories have no __init__.py. The optional
    # INT4 CUDA extension has its own build and is not part of this wheel.
    packages=find_namespace_packages(
        include=["vime", "vime.*", "vime_plugins", "vime_plugins.*"],
        exclude=[INT4_PACKAGE, f"{INT4_PACKAGE}.*", "*.__pycache__"],
    ),
    include_package_data=True,
    install_requires=_fetch_requirements("requirements.txt"),
    extras_require={},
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
