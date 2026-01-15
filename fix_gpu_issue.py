# fix_gpu_issue.py
import torch

def check_gpu():
    print("🔍 Checking GPU Availability")
    print("="*40)
    
    if torch.cuda.is_available():
        print(f"✅ GPU is available")
        print(f"✅ Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("❌ No GPU available - will use CPU")
    
    return torch.cuda.is_available()

def create_cpu_config():
    """Create a config that works on CPU"""
    
    config_content = """
MODEL:
  NUM_CLASSES: 8
  ARCH: "slowfast" 
  MODEL_NAME: "SlowFast"
  DROPOUT_RATE: 0.5

TRAIN:
  ENABLE: True
  BATCH_SIZE: 1  # Smaller for CPU
  CHECKPOINT_FILE_PATH: "https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_8x8_R50.pkl"
  FINETUNE: True

SOLVER:
  BASE_LR: 0.0001
  LR_POLICY: "cosine" 
  MAX_EPOCH: 10  # Fewer epochs for testing
  MOMENTUM: 0.9
  WEIGHT_DECAY: 0.0001

TEST:
  ENABLE: True
  BATCH_SIZE: 1

DATA:
  PATH_TO_DATA_DIR: "/home/mitsdu/atm_experiment/annotations"
  PATH_PREFIX: "/home/mitsdu/atm_experiment/videos" 
  NUM_FRAMES: 8  # Fewer frames for CPU
  SAMPLING_RATE: 8
  TRAIN_CROP_SIZE: 112  # Smaller for CPU
  TEST_CROP_SIZE: 112

NUM_GPUS: 0  # Force CPU usage
OUTPUT_DIR: "/home/mitsdu/atm_experiment/models/first_model"
"""
    
    with open("/home/mitsdu/atm_experiment/atm_cpu_config.yaml", "w") as f:
        f.write(config_content)
    
    print("✅ Created CPU-compatible config")

if __name__ == "__main__":
    has_gpu = check_gpu()
    create_cpu_config()
    
    if not has_gpu:
        print("\n⚠️  No GPU detected. We'll train on CPU (slower but will work)")
        print("📋 Using CPU-optimized configuration")
