#!/usr/bin/env python3
"""
Test script to verify dataset download and structure
"""

import os
import sys
from pathlib import Path

def test_dataset_structure():
    """Test if dataset has correct structure"""
    print("🔍 Testing dataset structure...")
    
    dataset_path = Path("Dataset")
    if not dataset_path.exists():
        print("❌ Dataset directory not found")
        return False
    
    print(f"✅ Dataset directory found: {dataset_path.absolute()}")
    
    # Check for all 10 digit folders
    expected_digits = set(str(i) for i in range(10))
    found_digits = set()
    
    for item in dataset_path.iterdir():
        if item.is_dir() and item.name in expected_digits:
            found_digits.add(item.name)
            
            # Count images in this digit folder
            image_files = list(item.glob("*.png")) + list(item.glob("*.jpg")) + list(item.glob("*.jpeg"))
            print(f"  Digit {item.name}: {len(image_files)} images")
    
    missing_digits = expected_digits - found_digits
    if missing_digits:
        print(f"❌ Missing digit folders: {sorted(missing_digits)}")
        return False
    
    print(f"✅ All 10 digit folders found: {sorted(found_digits)}")
    
    # Calculate total images
    total_images = 0
    for digit in range(10):
        digit_path = dataset_path / str(digit)
        if digit_path.exists():
            image_files = list(digit_path.glob("*.png")) + list(digit_path.glob("*.jpg")) + list(digit_path.glob("*.jpeg"))
            total_images += len(image_files)
    
    print(f"📊 Total images: {total_images}")
    
    if total_images < 100:  # Sanity check
        print("⚠️ Very few images found - dataset might be incomplete")
        return False
    
    print("✅ Dataset structure verification passed!")
    return True

def main():
    """Main test function"""
    print("=" * 60)
    print("🧪 DATASET STRUCTURE TEST")
    print("=" * 60)
    
    # Test current directory
    current_dir = Path.cwd()
    print(f"Current directory: {current_dir}")
    
    # List contents
    print("\nDirectory contents:")
    for item in current_dir.iterdir():
        if item.is_dir():
            print(f"  📁 {item.name}/")
        else:
            print(f"  📄 {item.name}")
    
    print("\n" + "=" * 60)
    
    # Test dataset structure
    success = test_dataset_structure()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 DATASET TEST PASSED!")
        print("You can now run:")
        print("  python train_rtx4060.py")
        print("  or")
        print("  python main.py --data_dir ./Dataset --mode quick")
    else:
        print("❌ DATASET TEST FAILED!")
        print("Please run: python setup_and_run.py")
        print("Or download manually from:")
        print("https://github.com/ardamavi/Sign-Language-Digits-Dataset/tree/master/Dataset")
    
    print("=" * 60)
    
    return success

if __name__ == "__main__":
    main()
