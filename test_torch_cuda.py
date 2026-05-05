import sys
import torch
import paddle
import paddleocr

def check_python():
    print(f"[INFO] Python version: {sys.version}")

def check_torch_cuda():
    print(f"[INFO] PyTorch version: {torch.__version__}")
    print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[INFO] CUDA version (from torch): {torch.version.cuda}")
        print(f"[INFO] GPU devices:")
        for i in range(torch.cuda.device_count()):
            print(f"  {i}: {torch.cuda.get_device_name(i)}")
            print(f"     Memory Allocated: {torch.cuda.memory_allocated(i)/1024**2:.2f} MB")
            print(f"     Memory Cached   : {torch.cuda.memory_reserved(i)/1024**2:.2f} MB")

def check_paddle():
    print(f"[INFO] PaddlePaddle version: {paddle.__version__}")
    print(f"[INFO] PaddlePaddle is compiled with CUDA: {paddle.is_compiled_with_cuda()}")
    if paddle.is_compiled_with_cuda():
        print(f"[INFO] CUDA device count (paddle): {paddle.device.cuda.device_count()}")
        for i in range(paddle.device.cuda.device_count()):
            print(f"  GPU {i}: {paddle.device.cuda.get_device_name(i)}")

def check_paddleocr():
    print(f"[INFO] PaddleOCR version: {paddleocr.__version__}")
    # Kiểm tra xem có GPU hay không
    try:
        ocr = paddleocr.PaddleOCR(lang='en', use_angle_cls=False, use_gpu=True)
        print("[INFO] PaddleOCR GPU is available and initialized successfully.")
    except Exception as e:
        print("[WARN] PaddleOCR GPU initialization failed:", e)
        try:
            ocr_cpu = paddleocr.PaddleOCR(lang='en', use_angle_cls=False, use_gpu=False)
            print("[INFO] PaddleOCR fallback to CPU works.")
        except Exception as e2:
            print("[ERROR] PaddleOCR CPU fallback failed:", e2)

if __name__ == "__main__":
    check_python()
    print("="*50)
    check_torch_cuda()
    print("="*50)
    check_paddle()
    print("="*50)
    check_paddleocr()
