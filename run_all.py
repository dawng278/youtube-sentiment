import subprocess
import os
import sys
import time

def run():
    print("="*50)
    print("    YOUTUBE SENTIMENT AI - STARTING SYSTEM")
    print("="*50)

    # 1. Start Backend
    print("\n[1/3] Khởi động Backend (FastAPI + BERT)...")
    python_path = os.path.join(os.getcwd(), "venv", "Scripts", "python.exe")
    if not os.path.exists(python_path):
        python_path = sys.executable

    backend_process = subprocess.Popen(
        [python_path, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=os.path.join(os.getcwd(), "backend")
    )

    # 2. Wait for backend
    time.sleep(5)

    # 3. Start Frontend (Vite)
    print("\n[2/3] Khởi động Frontend Dashboard (React + Vite)...")
    frontend_process = subprocess.Popen(
        ["npm", "run", "dev", "--", "--port", "3000"],
        cwd=os.path.join(os.getcwd(), "frontend"),
        shell=True
    )

    print("\n" + "="*50)
    print(" HỆ THỐNG ĐÃ SẴN SÀNG!")
    print(" Backend: http://localhost:8000")
    print(" Dashboard: http://localhost:3000")
    print("="*50)
    print("\nNhấn Ctrl+C để dừng toàn bộ hệ thống.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nĐang dừng hệ thống...")
        backend_process.terminate()
        frontend_process.terminate()
        print("Đã dừng.")

if __name__ == "__main__":
    run()
