#!/usr/bin/env python3
"""
Test Script for Trained Hybrid Tic-Tac-Toe Agent

This script evaluates the performance of the trained hybrid agent
against various opponents to assess its learning effectiveness.
"""

import random
import numpy as np
from collections import defaultdict
from typing import List
import tensorflow as tf
from tensorflow.keras import models
from tqdm import tqdm
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from environment import TicTacToe


class BaseAgent:
    """Base class for all agents."""
    def act(self, state, available): ...


class TestAgent(BaseAgent):
    """
    Test agent that loads and uses a trained model.
    
    This agent loads a pre-trained hybrid model and uses it for
    evaluation without any exploration (pure exploitation).
    """
    
    def __init__(self, model_path: str = None, q_table: dict = None):
        """
        Initialize the test agent.
        
        Args:
            model_path: Path to the trained Keras model
            q_table: Optional Q-table for fallback
        """
        self.model = None
        self.q_table = q_table
        self.use_dnn = False
        
        # Try to load DNN model
        if model_path:
            try:
                self.model = tf.keras.models.load_model(model_path)
                self.use_dnn = True
                print(f"✅ Loaded DNN model from {model_path}")
            except Exception as e:
                print(f"❌ Failed to load DNN model: {e}")
                print("💡 Trying alternative model paths...")
                
                # Try different extensions and paths (prioritize .keras format)
                alternative_paths = [
                    '../models/hybrid_agent_optimized.keras',  # Primary path
                    'hybrid_agent_optimized.keras',           # Local path
                    model_path.replace('.h5', '.keras'),
                    '../models/hybrid_agent_optimized.h5',    # Fallback
                    model_path.replace('.keras', '.h5'),
                    'hybrid_agent_optimized.h5'               # Last resort
                ]
                
                for alt_path in alternative_paths:
                    try:
                        self.model = tf.keras.models.load_model(alt_path)
                        self.use_dnn = True
                        print(f"✅ Loaded DNN model from {alt_path}")
                        break
                    except:
                        continue
        
        # If no DNN model, use Q-table (would need to be passed separately)
        if not self.use_dnn and q_table:
            self.q_table = q_table
            print(f"✅ Using Q-table with {len(q_table)} states")
        elif not self.use_dnn and not q_table:
            print("❌ No model or Q-table provided! Agent will play randomly.")
            self.q_table = {}
    
    def _state_to_key(self, state):
        """Convert state array to hashable key for Q-table."""
        return tuple(state.astype(int))
    
    def act(self, state: np.ndarray, available_moves: List[int]) -> int:
        """
        Choose action using trained model (exploitation only).
        
        Args:
            state: Current game state
            available_moves: List of valid moves
            
        Returns:
            Chosen action index
        """
        if self.use_dnn:
            # DNN prediction (exploitation only - no epsilon)
            q_vals = self.model.predict(state[np.newaxis, :], verbose=0)[0]
            masked = [q if i in available_moves else -np.inf
                      for i, q in enumerate(q_vals)]
            return int(np.argmax(masked))
        else:
            # Q-table lookup (exploitation only)
            state_key = self._state_to_key(state)
            if self.q_table and state_key in self.q_table:
                q_vals = self.q_table[state_key]
                masked = [q if i in available_moves else -np.inf
                          for i, q in enumerate(q_vals)]
                return int(np.argmax(masked))
            else:
                # Fallback to random if state not seen during training
                return random.choice(available_moves)


class RandomAgent(BaseAgent):
    """Random agent for testing and comparison."""
    def act(self, state, available):
        return random.choice(available)


def test_game(agent: BaseAgent, opponent: BaseAgent, env: TicTacToe):
    """
    Play a single test game between two agents.
    
    Args:
        agent: Agent to test (plays as X)
        opponent: Opponent agent (plays as O)
        env: Game environment
        
    Returns:
        Winner of the game (1 for agent, -1 for opponent, None for tie)
    """
    state = env.reset()
    
    while not env.done:
        # Choose agent based on current player
        acting_agent = agent if env.current_player == 1 else opponent
        action = acting_agent.act(state, env.available_moves())
        state, _, done, _ = env.step(action)
    
    return env.winner


def test_trained_agent(model_path: str = "../models/hybrid_agent_optimized.keras", 
                      test_games: int = 1000, 
                      seed: int = 42):
    """
    Test the trained hybrid agent over specified number of games.
    
    Args:
        model_path: Path to the trained model
        test_games: Number of test games to play
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with test results and statistics
    """
    print("🧪 TESTING TRAINED HYBRID AGENT")
    print("=" * 50)
    
    # Set random seeds
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    # Initialize environment and agents
    env = TicTacToe()
    agent = TestAgent(model_path)
    
    # Check if agent loaded successfully
    if not agent.use_dnn and not agent.q_table:
        print("  WARNING: No trained model found! Agent will play randomly.")
        print("   Make sure the model file exists and is in the correct format.")
        print("   Expected files: hybrid_agent_optimized.keras or hybrid_agent_optimized.h5")
        response = input("Continue with random agent? (y/n): ")
        if response.lower() != 'y':
            print("Test cancelled.")
            return None
    
    opponent = RandomAgent()
    
    # Test results tracking
    results = {"AGENT": 0, "OPPONENT": 0, "TIES": 0}
    game_outcomes = []
    
    print(f"🎯 Running {test_games:,} test games...")
    if agent.use_dnn:
        print(f"🤖 Agent: Trained DNN (exploitation mode)")
    elif agent.q_table:
        print(f"🤖 Agent: Trained Q-Table (exploitation mode)")
    else:
        print(f"🤖 Agent: Random (no trained model found)")
    print(f"🎲 Opponent: Random Player")
    print("-" * 50)
    
    # Run test games
    for game in tqdm(range(test_games), desc="Testing", unit="games"):
        winner = test_game(agent, opponent, env)
        
        if winner == 1:  # Agent wins
            results["AGENT"] += 1
            game_outcomes.append("W")
        elif winner == -1:  # Opponent wins
            results["OPPONENT"] += 1
            game_outcomes.append("L")
        else:  # Tie
            results["TIES"] += 1
            game_outcomes.append("T")
        
        # Progress report every 1k games
        if (game + 1) % 1000 == 0:
            played_so_far = game + 1
            current_wr = (results["AGENT"] / played_so_far) * 100
            tqdm.write(f"📈 Progress: {played_so_far:,}/{test_games:,} games — Win Rate: {current_wr:.2f}%")
    
    # Calculate final statistics
    total_games = sum(results.values())
    agent_wr = (results["AGENT"] / total_games) * 100
    opponent_wr = (results["OPPONENT"] / total_games) * 100
    tie_rate = (results["TIES"] / total_games) * 100
    
    # Print final results
    print("\n" + "=" * 50)
    print("📊 FINAL TEST RESULTS")
    print("=" * 50)
    print(f"🎮 Total Games: {total_games:,}")
    print(f"🏆 Agent Wins: {results['AGENT']:,} ({agent_wr:.2f}%)")
    print(f"💀 Opponent Wins: {results['OPPONENT']:,} ({opponent_wr:.2f}%)")
    print(f"🤝 Ties: {results['TIES']:,} ({tie_rate:.2f}%)")
    
    # Performance assessment
    print("\n📈 PERFORMANCE ASSESSMENT")
    print("-" * 30)
    if agent_wr >= 95:
        print("🌟 EXCELLENT: Agent shows near-optimal performance!")
    elif agent_wr >= 85:
        print("✅ GOOD: Agent performs well above random level")
    elif agent_wr >= 70:
        print("⚠️  FAIR: Agent shows some learning but room for improvement")
    else:
        print("❌ POOR: Agent performance needs significant improvement")
    
    # Return results for further analysis
    return {
        'results': results,
        'statistics': {
            'agent_win_rate': agent_wr,
            'opponent_win_rate': opponent_wr,
            'tie_rate': tie_rate,
            'total_games': total_games
        },
        'game_outcomes': game_outcomes,
        'agent_type': 'DNN' if agent.use_dnn else 'Q-Table' if agent.q_table else 'Random'
    }


def run_comprehensive_tests():
    """Run a comprehensive test suite."""
    print("🔬 COMPREHENSIVE AGENT TESTING SUITE")
    print("=" * 60)
    
    # Test with different model paths
    model_paths = [
        "../models/hybrid_agent_optimized.keras",
        "../models/hybrid_agent_optimized.h5",
        "hybrid_agent_optimized.keras",
        "hybrid_agent_optimized.h5"
    ]
    
    for model_path in model_paths:
        print(f"\n🧪 Testing with model: {model_path}")
        print("-" * 40)
        
        try:
            results = test_trained_agent(model_path, test_games=1000)
            if results:
                print(f"✅ Test completed successfully!")
                break
        except Exception as e:
            print(f"❌ Test failed: {e}")
            continue
    else:
        print("\n❌ No valid model found. Please ensure the model is trained first.")
        print("   Run: python src/train_hybrid_agent.py")


if __name__ == "__main__":
    # Run comprehensive tests
    run_comprehensive_tests() 