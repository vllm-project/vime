import re
from pathlib import Path

from setuptools import find_namespace_packages, setup

INT4_PACKAGE = "vime.backends.megatron_utils.kernels.int4_qat"
ROOT = Path(__file__).resolve().parent
VERSION = "0.4.0"
REPO = "vllm-project/vime"
REPO_URL = f"https://github.com/{REPO}"


def _fetch_requirements(path: str) -> list[str]:
    with open(ROOT / path, encoding="utf-8") as fd:
        lines = (raw.split("#", 1)[0].strip() for raw in fd)
        return [line for line in lines if line]


def _pypi_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    ref = f"v{VERSION}"
    raw_base_url = f"https://raw.githubusercontent.com/{REPO}/{ref}"

    def replace(match):
        image, label, target = match.groups()
        if target.startswith(("http://", "https://", "#", "/", "mailto:")):
            return match.group(0)
        path = target.removeprefix("./")
        if image:
            url = f"{raw_base_url}/{path}"
        else:
            kind = "tree" if path.endswith("/") else "blob"
            url = f"{REPO_URL}/{kind}/{ref}/{path}"
        return f"{image}[{label}]({url})"

    return re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", replace, readme)


DEPS_REQUIRES = _fetch_requirements("requirements.txt")
LONG_DESCRIPTION = _pypi_readme()

setup(
    author="Vime Team",
    name="vime",
    version=VERSION,
    description="LLM reinforcement learning with Megatron and vLLM",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url=REPO_URL,
    license_expression="Apache-2.0",
    packages=find_namespace_packages(
        include=["vime", "vime.*", "vime_plugins", "vime_plugins.*", "scripts", "scripts.*", "tools", "tools.*"],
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
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Distributed Computing",
    ],
)
