#!/usr/bin/env python3
"""
Tic-Tac-Toe AI - Online Web Interface
Quick launcher for the web-based game interface
"""

import sys
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_dir))

if __name__ == '__main__':
    from web_server import main
    main()
