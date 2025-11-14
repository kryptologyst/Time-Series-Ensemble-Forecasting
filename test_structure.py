#!/usr/bin/env python3
"""Test script to verify project structure without requiring all dependencies."""

import sys
from pathlib import Path

def test_project_structure():
    """Test that all required files and directories exist."""
    print("🔍 Testing project structure...")
    
    required_files = [
        "README.md",
        "requirements.txt", 
        ".gitignore",
        "config/config.yaml",
        "src/__init__.py",
        "src/main.py",
        "src/utils/__init__.py",
        "src/utils/config.py",
        "src/utils/logging_config.py",
        "src/data/__init__.py",
        "src/data/data_generator.py",
        "src/models/__init__.py",
        "src/models/base_model.py",
        "src/models/arima_model.py",
        "src/models/prophet_model.py",
        "src/models/lstm_model.py",
        "src/models/transformer_model.py",
        "src/models/ensemble_model.py",
        "src/visualization/__init__.py",
        "src/visualization/plotting.py",
        "tests/test_data_generator.py",
        "tests/test_models.py",
        "streamlit_app.py",
        "demo.py"
    ]
    
    required_dirs = [
        "src",
        "src/models",
        "src/data", 
        "src/utils",
        "src/visualization",
        "config",
        "tests",
        "notebooks",
        "data",
        "data/raw",
        "data/processed",
        "models",
        "models/saved",
        "models/checkpoints",
        "logs",
        "plots",
        "results"
    ]
    
    missing_files = []
    missing_dirs = []
    
    # Check files
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
    
    # Check directories
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing_dirs.append(dir_path)
    
    # Report results
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
    else:
        print("✅ All required files present")
    
    if missing_dirs:
        print(f"❌ Missing directories: {missing_dirs}")
    else:
        print("✅ All required directories present")
    
    if not missing_files and not missing_dirs:
        print("\n🎉 Project structure is complete!")
        return True
    else:
        print("\n⚠️  Project structure has issues")
        return False


def test_imports():
    """Test basic imports without heavy dependencies."""
    print("\n🔍 Testing basic imports...")
    
    try:
        # Test basic Python imports
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        print("✅ Basic scientific packages imported successfully")
        
        # Test our modules (without heavy dependencies)
        sys.path.append(str(Path(__file__).parent / "src"))
        
        from src.utils.config import Config
        print("✅ Config module imported successfully")
        
        from src.data.data_generator import SyntheticDataGenerator
        print("✅ Data generator module imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def main():
    """Run all tests."""
    print("🚀 Time Series Ensemble Forecasting - Structure Test")
    print("=" * 60)
    
    structure_ok = test_project_structure()
    imports_ok = test_imports()
    
    print("\n📊 TEST SUMMARY:")
    print("-" * 20)
    print(f"Structure: {'✅ PASS' if structure_ok else '❌ FAIL'}")
    print(f"Imports: {'✅ PASS' if imports_ok else '❌ FAIL'}")
    
    if structure_ok and imports_ok:
        print("\n🎉 All tests passed! Project is ready.")
        print("\n💡 Next steps:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Run demo: python demo.py")
        print("   3. Launch web app: streamlit run streamlit_app.py")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please check the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
