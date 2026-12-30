
import io
import sys
import contextlib

def core_run_python(code: str) -> str:
    """
    Execute arbitrary Python code and capture any printed output.

    This tool is intended for quick, self-contained code snippets. The code runs
    in a fresh local namespace and cannot directly affect the host process
    (though side-effects like file writes or network calls are possible).

    Args:
        code (str): A string containing valid Python code.

    Returns:
        str: The captured stdout from the execution, or a success message if no
             output was produced. If an exception occurs, the error traceback
             is returned as a string.
    """
    local_namespace = {}
    stdout_capture = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_capture):
            exec(code, globals(), local_namespace)
        output = stdout_capture.getvalue()
        return output if output else "Code executed successfully (no output)."
    except Exception as e:
        return f"Execution error: {e}"
