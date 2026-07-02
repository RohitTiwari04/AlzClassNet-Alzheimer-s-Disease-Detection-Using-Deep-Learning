"""
Configuration loader for the AlzClassNet project.
Loads environment variables from .env file or uses defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if it exists
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    print(f"⚠️  Warning: .env file not found at {env_path}")
    print("    Copy .env.example to .env and configure for your environment")

class Config:
    """Configuration class with environment variable fallbacks"""
    
    @staticmethod
    def get_dataset_path():
        """Get dataset path from environment or use default relative path"""
        return os.getenv("DATASET_PATH", "./dataset_mri")
    
    @staticmethod
    def get_batch_size():
        """Get batch size from environment"""
        return int(os.getenv("BATCH_SIZE", "8"))
    
    @staticmethod
    def get_epochs():
        """Get number of epochs from environment"""
        return int(os.getenv("EPOCHS", "10"))
    
    @staticmethod
    def get_learning_rate():
        """Get learning rate from environment"""
        return float(os.getenv("LEARNING_RATE", "0.001"))
    
    @staticmethod
    def get_device():
        """Get device (cuda/cpu) from environment"""
        device = os.getenv("DEVICE", "cuda").lower()
        return device if device in ["cuda", "cpu"] else "cuda"
    
    @staticmethod
    def get_train_split():
        """Get training data split ratio"""
        return float(os.getenv("TRAIN_SPLIT", "0.8"))
    
    @staticmethod
    def get_val_split():
        """Get validation data split ratio"""
        return float(os.getenv("VAL_SPLIT", "0.1"))
    
    @staticmethod
    def get_test_split():
        """Get test data split ratio"""
        return float(os.getenv("TEST_SPLIT", "0.1"))
    
    @staticmethod
    def get_random_seed():
        """Get random seed for reproducibility"""
        return int(os.getenv("RANDOM_SEED", "42"))


if __name__ == "__main__":
    # Test configuration loading
    print("Current Configuration:")
    print(f"Dataset Path: {Config.get_dataset_path()}")
    print(f"Batch Size: {Config.get_batch_size()}")
    print(f"Epochs: {Config.get_epochs()}")
    print(f"Learning Rate: {Config.get_learning_rate()}")
    print(f"Device: {Config.get_device()}")
