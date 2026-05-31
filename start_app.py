import subprocess
import time
import sys
import os

BACKEND_DIR = "app"
FRONTEND_DIR = "frontend"

def main():
    print("Starting application")

    root_dir = os.path.abspath(os.path.dirname(__file__))

    backend_env = os.environ.copy()
    if "PYTHONPATH" in backend_env:
        backend_env["PYTHONPATH"] = f"{root_dir}{os.pathsep}{backend_env['PYTHONPATH']}"
    else:
        backend_env["PYTHONPATH"] = root_dir

    print("Booting FastAPI (Backend)...")
    backend_cmd = [sys.executable, "-m", "uvicorn", "api_main:app", "--host", "127.0.0.1", "--port", "8000"]
    
    backend_process = subprocess.Popen(backend_cmd, cwd=BACKEND_DIR, env=backend_env)

    time.sleep(10)

    print("Booting React (Frontend)...")
    frontend_process = subprocess.Popen(["npm", "run", "dev"], cwd=FRONTEND_DIR, shell=True)

    print("\nStudio is running! Press Ctrl+C in this terminal to shut down.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
        backend_process.terminate()
        frontend_process.terminate()
        sys.exit(0)

if __name__ == "__main__":
    main()