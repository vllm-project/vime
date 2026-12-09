"""
Python subprocess execution with code checks and resource limits.

This module provides:
- PythonSandbox: Python code execution with checks and resource limits
- ToolRegistry: Tool registration and execution management
- Memory management utilities
"""

import ast
import asyncio
import gc
import logging
import os
import re
import sys
import tempfile
from contextlib import contextmanager, suppress
from typing import Any

import psutil

logger = logging.getLogger(__name__)

# Restrict builtin capabilities at execution time, without reserving these names
# as ordinary variables or function parameters in generated code.
_BLOCKED_BUILTINS = {
    "eval",
    "exec",
    "open",
    "input",
    "compile",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
}
_BLOCKED_MODULES = {"sys", "os", "subprocess", "shutil", "glob", "pathlib", "resource"}

# Configuration for tool execution
TOOL_CONFIGS = {
    "max_turns": 4,
    "max_tool_calls": 4,
    "max_consecutive_memory_errors": 3,  # Break retry cycle after N consecutive memory errors
    "tool_concurrency": 8,  # Conservative: avoid RSS pressure on RolloutManager
    # Python interpreter settings
    "python_timeout": 120,  # 2 minutes for complex calculations
    "python_memory_limit": "4GB",  # 4GB per Python process
    "python_cpu_limit": 1,
    # Memory management settings
    "max_memory_usage": 12288,  # 12GB total (75% of 16GB)
    "cleanup_threshold": 6144,  # 6GB
    "aggressive_cleanup_threshold": 3072,  # 3GB
    "force_cleanup_threshold": 9216,  # 9GB
}

# Global semaphore for controlling concurrent tool executions
SEMAPHORE = asyncio.Semaphore(TOOL_CONFIGS["tool_concurrency"])


def get_memory_usage() -> float:
    """Get current memory usage in MB"""
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024


def cleanup_memory():
    """Force garbage collection to free memory"""
    gc.collect()


def aggressive_cleanup_memory():
    """More aggressive memory cleanup"""
    # Force multiple garbage collection cycles
    for _ in range(3):
        gc.collect()

    # Force glibc to return freed memory to the OS.
    # Without this, Python's allocator holds onto freed pages due to
    # heap fragmentation, causing RSS to stay high even after gc.collect().
    # Try multiple libc paths for compatibility across different Linux distros
    # (including Ascend NPU servers).
    for libc_path in ("libc.so.6", "libc.musl.so.1", "libc.so"):
        try:
            import ctypes

            ctypes.CDLL(libc_path).malloc_trim(0)
            break
        except (OSError, AttributeError):
            continue


def check_and_cleanup_memory():
    """Check memory usage and perform appropriate cleanup"""
    current_memory = get_memory_usage()

    if current_memory > TOOL_CONFIGS["force_cleanup_threshold"]:
        # Force aggressive cleanup
        aggressive_cleanup_memory()
        return f"Warning: High memory usage ({current_memory:.1f}MB), performed aggressive cleanup"
    elif current_memory > TOOL_CONFIGS["cleanup_threshold"]:
        # Normal cleanup
        cleanup_memory()
        return f"Info: Memory usage ({current_memory:.1f}MB), performed cleanup"
    elif current_memory > TOOL_CONFIGS["aggressive_cleanup_threshold"]:
        # Light cleanup
        gc.collect()
        return f"Info: Memory usage ({current_memory:.1f}MB), performed light cleanup"

    return None


class PythonSandbox:
    """Python subprocess runner with time and resource limits."""

    def __init__(self, timeout: int = 10, memory_limit: str = "100MB"):
        self.timeout = timeout
        self.memory_limit = memory_limit
        match = re.fullmatch(r"([1-9]\d*)\s*(B|KB|MB|GB)", memory_limit.strip(), re.IGNORECASE)
        if match is None:
            raise ValueError("memory_limit must be a positive size such as '100MB' or '4GB'")
        self.memory_limit_bytes = int(match[1]) * 1024 ** ("B", "KB", "MB", "GB").index(match[2].upper())
        self.allowed_modules = {
            "math",
            "random",
            "datetime",
            "collections",
            "itertools",
            "functools",
            "operator",
            "statistics",
            "decimal",
            "fractions",
        }

    def _check_code_safety(self, code: str) -> tuple[bool, str]:
        """Validate imports and reject private runtime access."""
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, f"Invalid Python syntax: {exc}"

        all_imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("__"):
                    return False, f"Reference to '{node.id}' is not allowed"
            elif isinstance(node, ast.Attribute):
                if node.attr.lstrip("_") in _BLOCKED_MODULES or node.attr.startswith("__"):
                    return False, f"Access to '{node.attr}' is not allowed"
            elif isinstance(node, ast.alias):
                if node.name in _BLOCKED_BUILTINS or node.name in _BLOCKED_MODULES or node.name.startswith("_"):
                    return False, f"Import of '{node.name}' is not allowed"
            if isinstance(node, ast.Import):
                all_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    return False, "Relative imports are not allowed"
                all_imports.add(node.module.split(".")[0])

        for imp in all_imports:
            if imp not in self.allowed_modules:
                return False, f"Import of '{imp}' is not allowed"

        return True, "Code passed checks"

    @contextmanager
    def _create_safe_environment(self):
        """Create safe execution environment with temporary directory"""
        # Create temporary directory
        temp_dir = tempfile.mkdtemp(prefix="python_sandbox_")

        try:
            # Create safe Python script
            script_path = os.path.join(temp_dir, "code.py")

            # Set environment variables
            env = os.environ.copy()
            env["PYTHONPATH"] = temp_dir
            env["PYTHONUNBUFFERED"] = "1"

            yield script_path, env, temp_dir

        finally:
            # Clean up temporary directory
            try:
                import shutil

                shutil.rmtree(temp_dir)
            except Exception:
                pass

    async def execute_code(self, code: str) -> str:
        """Execute Python code in sandbox with safety checks"""
        # Check memory usage before execution
        current_memory = get_memory_usage()
        if current_memory > TOOL_CONFIGS["max_memory_usage"]:
            aggressive_cleanup_memory()
            # Re-check after cleanup — gc.collect + malloc_trim may free enough
            current_memory = get_memory_usage()
            if current_memory > TOOL_CONFIGS["max_memory_usage"]:
                return "Error: Memory usage too high, please try again"

        # Check code safety
        is_safe, message = self._check_code_safety(code)
        if not is_safe:
            return f"Error: {message}"

        # Keep wrapper imports out of the generated code's global namespace.
        wrapped_code = (
            "import builtins\nimport resource\n"
            f"resource.setrlimit(resource.RLIMIT_AS, ({self.memory_limit_bytes}, {self.memory_limit_bytes}))\n"
            f"allowed_builtins = {{name: value for name, value in vars(builtins).items() if name not in {sorted(_BLOCKED_BUILTINS)!r}}}\n"
            f"exec(compile({code!r}, '<tool>', 'exec'), {{'__builtins__': allowed_builtins}})\n"
        )

        with self._create_safe_environment() as (script_path, env, temp_dir):
            # Write code to file
            with open(script_path, "w") as f:
                f.write(wrapped_code)

            process = None
            try:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    "-u",
                    script_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    cwd=temp_dir,
                )

                try:
                    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=self.timeout)
                    stdout = stdout.decode(errors="replace").strip()
                    stderr = stderr.decode(errors="replace").strip()

                    if process.returncode == 0:
                        result = f"Output:\n{stdout}" if stdout else ""
                        if stderr:
                            result += f"\nErrors:\n{stderr}"
                    else:
                        result = f"Error: Process exited with code {process.returncode}\n{stderr}"

                except asyncio.TimeoutError:
                    result = f"Error: Code execution timed out after {self.timeout} seconds"

            except Exception as e:
                result = f"Error: Failed to execute code: {str(e)}"
            finally:
                if process is not None:
                    if process.returncode is None:
                        with suppress(ProcessLookupError):
                            process.kill()
                    await process.communicate()

            # Check memory usage after execution and cleanup if needed
            cleanup_message = check_and_cleanup_memory()
            if cleanup_message:
                logger.debug("Memory cleanup: %s", cleanup_message)

            return result


class ToolRegistry:
    """Tool registry, manages available tools and their execution"""

    def __init__(self):
        self.tools = {}
        self.python_sandbox = PythonSandbox(
            timeout=TOOL_CONFIGS["python_timeout"], memory_limit=TOOL_CONFIGS["python_memory_limit"]
        )
        self._register_default_tools()

    def _register_default_tools(self):
        """Register default tools in the registry"""
        # Python code interpreter
        self.register_tool(
            "code_interpreter",
            {
                "type": "function",
                "function": {
                    "name": "code_interpreter",
                    "description": "Execute Python code in a subprocess with code checks and resource limits.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string", "description": "The Python code to execute"}},
                        "required": ["code"],
                    },
                },
            },
        )

    def register_tool(self, name: str, tool_spec: dict[str, Any]):
        """Register a new tool in the registry"""
        self.tools[name] = tool_spec

    def get_tool_specs(self) -> list[dict[str, Any]]:
        """Get all tool specifications as a list"""
        return list(self.tools.values())

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool call with the given arguments"""
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found"

        async with SEMAPHORE:
            if tool_name == "code_interpreter":
                return await self._execute_python(arguments)
            else:
                return f"Error: Tool '{tool_name}' not implemented"

    async def _execute_python(self, arguments: dict[str, Any]) -> str:
        """Execute Python code using the sandbox"""
        code = arguments.get("code", "")
        if not code.strip():
            return "Error: No code provided"

        # Execute code in sandbox
        result = await self.python_sandbox.execute_code(code)
        return result


# Global tool registry instance
tool_registry = ToolRegistry()
