"""
Quick Setup and Run Script
This script helps you set up and run the Stock Price Prediction project
"""

import os
import sys
import subprocess

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60)

def check_file_exists(filepath):
    """Check if a file exists"""
    return os.path.exists(filepath)

def main():
    print_header("📈 Stock Price Prediction - Quick Setup")
    
    # Check Python version
    print("\n1️⃣  Checking Python version...")
    py_version = sys.version_info
    if py_version.major >= 3 and py_version.minor >= 8:
        print(f"   ✓ Python {py_version.major}.{py_version.minor}.{py_version.micro} detected")
    else:
        print(f"   ✗ Python 3.8+ required. You have {py_version.major}.{py_version.minor}")
        return
    
    # Check for required datasets
    print("\n2️⃣  Checking for required datasets...")
    
    required_files = {
        'NSE-TATA-Global-Beverages-Limited.csv': 'NSE TATA stock historical data',
        'stock_data.csv': 'Multi-stock dataset (AAPL, TSLA, FB, MSFT)'
    }
    
    missing_files = []
    for file, description in required_files.items():
        if check_file_exists(file):
            print(f"   ✓ {file} found")
        else:
            print(f"   ✗ {file} NOT FOUND - {description}")
            missing_files.append(file)
    
    if missing_files:
        print("\n⚠️  IMPORTANT: Missing dataset files!")
        print("   Please add the following files to the project directory:")
        for file in missing_files:
            print(f"   - {file}")
        print("\n   Sample formats are provided in *_SAMPLE.csv files")
        print("\n   Do you want to continue anyway? (y/n): ", end='')
        choice = input().lower()
        if choice != 'y':
            print("\n   Exiting setup. Please add the required datasets first.")
            return
    
    # Install dependencies
    print("\n3️⃣  Installing dependencies...")
    print("   This may take a few minutes...\n")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("\n   ✓ All dependencies installed successfully!")
    except subprocess.CalledProcessError:
        print("\n   ✗ Failed to install dependencies")
        print("   Please run manually: pip install -r requirements.txt")
        return
    
    # Training options
    print_header("🚀 Ready to Start!")
    
    print("\nWhat would you like to do?")
    print("1. Train LSTM Model (Part 1)")
    print("2. Launch Dashboard (Part 2)")
    print("3. Both (Train model, then launch dashboard)")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == '1':
        print_header("Training LSTM Model")
        print("\nStarting training script...")
        print("This may take several minutes depending on your hardware.\n")
        os.system(f"{sys.executable} train_lstm_model.py")
        
    elif choice == '2':
        print_header("Launching Dashboard")
        
        # Check if model exists
        if not check_file_exists('saved_model.h5'):
            print("\n⚠️  Warning: saved_model.h5 not found!")
            print("   The dashboard will load, but predictions won't work.")
            print("   Please train the model first using option 1.\n")
            input("Press Enter to continue anyway or Ctrl+C to cancel...")
        
        print("\nStarting dashboard...")
        print("Dashboard will be available at: http://127.0.0.1:8050/\n")
        os.system(f"{sys.executable} dashboard.py")
        
    elif choice == '3':
        print_header("Training Model & Launching Dashboard")
        
        print("\nStep 1: Training LSTM Model...")
        os.system(f"{sys.executable} train_lstm_model.py")
        
        print("\n\nStep 2: Launching Dashboard...")
        print("Dashboard will be available at: http://127.0.0.1:8050/\n")
        input("Press Enter to launch dashboard...")
        os.system(f"{sys.executable} dashboard.py")
        
    elif choice == '4':
        print("\nExiting. Thank you!")
        return
    else:
        print("\n✗ Invalid choice. Please run the script again.")
    
    print_header("Setup Complete!")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ Setup cancelled by user.")
    except Exception as e:
        print(f"\n✗ An error occurred: {e}")
