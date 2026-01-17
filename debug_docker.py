import subprocess
import sys

with open("debug_output.txt", "w", encoding="utf-8") as f:
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, text=True)
        f.write("STDOUT:\n")
        f.write(result.stdout)
        f.write("\nSTDERR:\n")
        f.write(result.stderr)
        f.write(f"\nReturn Code: {result.returncode}")
    except Exception as e:
        f.write(f"Exception: {e}")
