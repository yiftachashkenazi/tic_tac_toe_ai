#!/usr/bin/env python3
"""
Setup Test Script

This script verifies that all components of the Tic-Tac-Toe AI project
are properly configured and can be imported.
"""

import sys
import os

def test_imports():
    """Test that all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import tensorflow as tf
        print("✅ TensorFlow imported successfully")
    except ImportError as e:
        print(f"❌ TensorFlow import failed: {e}")
        return False
    
    try:
        from tqdm import tqdm
        print("✅ tqdm imported successfully")
    except ImportError as e:
        print(f"❌ tqdm import failed: {e}")
        return False
    
    return True

def test_environment():
    """Test that the game environment works."""
    print("\n🎮 Testing game environment...")
    
    try:
        sys.path.append('src')
        from environment import TicTacToe
        
        env = TicTacToe()
        state = env.reset()
        
        print(f"✅ Environment created successfully")
        print(f"   Initial state shape: {state.shape}")
        print(f"   Available moves: {env.available_moves()}")
        
        # Test a simple move
        state, reward, done, info = env.step(0)
        print(f"   After move to position 0: {state}")
        print(f"   Game done: {done}")
        
        return True
    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        return False

def test_agent():
    """Test that the agent can be created."""
    print("\n🤖 Testing agent creation...")
    
    try:
        sys.path.append('src')
        from train_hybrid_agent import HybridQAgent
        
        agent = HybridQAgent("TestAgent", 9, 9)
        print("✅ Hybrid agent created successfully")
        
        # Test agent can act
        from environment import TicTacToe
        env = TicTacToe()
        state = env.reset()
        action = agent.act(state, env.available_moves())
        print(f"   Agent chose action: {action}")
        
        return True
    except Exception as e:
        print(f"❌ Agent test failed: {e}")
        return False

def test_model_loading():
    """Test if trained model can be loaded."""
    print("\n📦 Testing model loading...")
    
    model_paths = [
        "models/hybrid_agent_optimized.keras",  # Primary format
        "models/hybrid_agent_optimized.h5"      # Alternative format
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            try:
                import tensorflow as tf
                model = tf.keras.models.load_model(path)
                print(f"✅ Model loaded successfully from {path}")
                print(f"   Model summary: {model.count_params()} parameters")
                return True
            except Exception as e:
                print(f"❌ Failed to load model from {path}: {e}")
    
    print("⚠️  No trained model found. You'll need to train the AI first.")
    print("   Run: python src/train_hybrid_agent.py")
    return False

def main():
    """Run all tests."""
    print("🚀 Tic-Tac-Toe AI Project Setup Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_environment,
        test_agent,
        test_model_loading
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Project is ready to use.")
        print("\nNext steps:")
        print("1. Train the AI: python src/train_hybrid_agent.py")
        print("2. Test performance: python tests/test_agent.py")
        print("3. Play against AI: python src/play_against_ai.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Check Python version (3.7+ required)")
        print("3. Verify file structure")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 