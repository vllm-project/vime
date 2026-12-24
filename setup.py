from pathlib import Path

from setuptools import find_namespace_packages, setup

INT4_PACKAGE = "vime.backends.megatron_utils.kernels.int4_qat"
ROOT = Path(__file__).resolve().parent


def _fetch_requirements(path):
    with open(ROOT / path, encoding="utf-8") as fd:
        lines = (raw.split("#", 1)[0].strip() for raw in fd)
        return [line for line in lines if line]


DEPS_REQUIRES = _fetch_requirements("requirements.txt")

setup(
    author="Vime Team",
    name="vime",
    version="0.4.0",
    description="LLM reinforcement learning with Megatron and vLLM",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    url="https://github.com/vllm-project/vime",
    packages=find_namespace_packages(
        include=["vime", "vime.*", "vime_plugins", "vime_plugins.*", "scripts", "scripts.*"],
        exclude=[INT4_PACKAGE, f"{INT4_PACKAGE}.*", "*.__pycache__"],
    ),
    py_modules=["train"],
    package_data={
        "scripts": ["models/*.sh"],
    },
    include_package_data=True,
    install_requires=[],
    # "deps" is the default CUDA dependency set.
    extras_require={
        "deps": DEPS_REQUIRES,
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
