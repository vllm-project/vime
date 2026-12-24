import os
import re
import subprocess
from pathlib import Path

from setuptools import find_namespace_packages, setup
from setuptools.command.sdist import sdist as _sdist

INT4_PACKAGE = "vime.backends.megatron_utils.kernels.int4_qat"
ROOT = Path(__file__).resolve().parent
VERSION = "0.4.0"
DEFAULT_REPO_URL = "https://github.com/vllm-project/vime"


def _fetch_requirements(path):
    with open(ROOT / path, encoding="utf-8") as fd:
        lines = (raw.split("#", 1)[0].strip() for raw in fd)
        return [line for line in lines if line]


class _SdistCommand(_sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        self.copy_file(str(ROOT / "requirements.txt"), str(Path(base_dir) / "requirements.txt"))


def _git(*args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _readme_url():
    repo = os.environ.get("VIME_REPO_URL") or _git("config", "--get", "remote.origin.url") or DEFAULT_REPO_URL
    repo = re.sub(r"^https://[^/@]+@", "https://", repo)
    repo = repo.replace("git@github.com:", "https://github.com/").removesuffix(".git").rstrip("/")
    ref = os.environ.get("VIME_README_REF") or _git("rev-parse", "HEAD") or f"v{VERSION}"
    raw = (
        os.environ.get("VIME_README_RAW_BASE")
        or f"https://raw.githubusercontent.com/{repo.split('github.com/')[-1]}/{ref}"
    )
    return repo, ref, raw.rstrip("/")


def _pypi_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    repo_url, ref, raw_base_url = _readme_url()

    def replace(match):
        image, label, target = match.groups()
        if target.startswith(("http://", "https://", "#", "/", "mailto:")):
            return match.group(0)
        path = target.removeprefix("./")
        is_dir = path.endswith("/") or (ROOT / path).is_dir()
        if image:
            url = f"{raw_base_url}/{path}"
        else:
            kind = "tree" if is_dir else "blob"
            url = f"{repo_url}/{kind}/{ref}/{path}"
        return f"{image}[{label}]({url})"

    return re.sub(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)", replace, readme)


DEPS_REQUIRES = _fetch_requirements("requirements.txt")
LONG_DESCRIPTION = _pypi_readme()

setup(
    author="Vime Team",
    name="vime",
    version="0.4.0",
    cmdclass={"sdist": _SdistCommand},
    description="LLM reinforcement learning with Megatron and vLLM",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url=DEFAULT_REPO_URL,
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
        "Environment :: GPU :: NVIDIA CUDA",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Distributed Computing",
    ],
)
