#!/usr/bin/env python
"""
Quick setup script for Portfolio Management Streamlit App
Installs dependencies and provides startup options
"""

import subprocess
import sys
import os

def install_dependencies():
    """Install required packages"""
    print("Installing dependencies from requirements.txt...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True)
    print("✓ Dependencies installed successfully!")

def run_streamlit():
    """Run the Streamlit app"""
    print("\n" + "="*60)
    print("Starting Portfolio Management Streamlit App")
    print("="*60)
    print("\nApp will open at: http://127.0.0.1:8501")
    print("Press Ctrl+C to stop\n")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])

def main():
    print("\n" + "="*60)
    print("Portfolio Management - Streamlit Setup")
    print("="*60 + "\n")
    
    # Check if requirements are installed
    try:
        import streamlit
        print("✓ Streamlit already installed")
    except ImportError:
        print("✗ Streamlit not found")
        response = input("Install dependencies now? (y/n): ").lower()
        if response == 'y':
            install_dependencies()
        else:
            print("Cannot proceed without dependencies. Exiting.")
            sys.exit(1)
    
    # Run the app
    run_streamlit()

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nApp stopped by user.")
        sys.exit(0)
