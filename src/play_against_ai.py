#!/usr/bin/env python3
"""
Interactive Tic-Tac-Toe Game Against Trained AI

This script provides an interactive interface for playing against the trained
hybrid Tic-Tac-Toe AI agent with a beautiful ASCII art interface.
"""

import numpy as np
import os
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))
# Add tests directory to path for TestAgent import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'tests'))

from test_agent import TestAgent
from environment import TicTacToe


def print_board(board):
    """
    Pretty print the board with X, O and numbers for empty cells.
    
    Args:
        board: Current game board as numpy array
    """
    symbols = {0: ' ', 1: 'X', -1: 'O'}
    board = board.reshape(3, 3)
    
    print("\n")
    print("     Current Board:")
    print("  ─────────────────")
    
    for i in range(3):
        print("     ", end="")
        for j in range(3):
            val = board[i, j]
            if val == 0:
                # Show position number for empty cells
                print(f"{i*3 + j + 1}", end="")
            else:
                print(symbols[val], end="")
            if j < 2:
                print(" │ ", end="")
        print()
        if i < 2:
            print("    ───┼───┼───")
    print("  ─────────────────")


def get_human_move(available_moves):
    """
    Get and validate human player's move.
    
    Args:
        available_moves: List of available move positions
        
    Returns:
        Valid move position (0-8)
    """
    while True:
        try:
            print("\nAvailable positions:", [pos + 1 for pos in available_moves])
            move = int(input("Enter your move (1-9): ")) - 1
            if move in available_moves:
                return move
            else:
                print("❌ Invalid move! Position already taken or out of range.")
        except ValueError:
            print("❌ Please enter a number between 1 and 9.")


def play_game():
    """
    Main game loop for human vs AI.
    
    Returns:
        Winner of the game (1 for AI, -1 for human, None for tie)
    """
    print("\n🎮 Welcome to Tic-Tac-Toe vs AI!")
    print("================================")
    print("You'll play as O (second player)")
    print("AI plays as X (first player)")
    print("Enter numbers 1-9 to make your move:")
    print("""
    1 │ 2 │ 3
   ───┼───┼───
    4 │ 5 │ 6
   ───┼───┼───
    7 │ 8 │ 9
    """)
    
    # Initialize game
    env = TicTacToe()
    
    # Try to load the trained model (prioritize .keras format)
    model_paths = [
        "../models/hybrid_agent_optimized.keras",  # Primary path
        "hybrid_agent_optimized.keras",           # Local path
        "../models/hybrid_agent_optimized.h5",    # Fallback
        "hybrid_agent_optimized.h5"               # Last resort
    ]
    
    ai_agent = None
    for model_path in model_paths:
        try:
            ai_agent = TestAgent(model_path=model_path)
            if ai_agent.use_dnn or ai_agent.q_table:
                break
        except:
            continue
    
    if not ai_agent or (not ai_agent.use_dnn and not ai_agent.q_table):
        print("⚠️  Warning: No trained model found. AI will play randomly.")
        print("   To train the AI, run: python src/train_hybrid_agent.py")
        ai_agent = TestAgent()  # This will create a random agent
    
    state = env.reset()
    
    # Game loop
    while not env.done:
        print_board(state)
        
        if env.current_player == 1:  # AI's turn
            print("\n🤖 AI is thinking...")
            action = ai_agent.act(state, env.available_moves())
            print(f"🤖 AI chose position {action + 1}")
        else:  # Human's turn
            action = get_human_move(env.available_moves())
        
        # Make move
        state, _, _, _ = env.step(action)
    
    # Game over - show final board and result
    print_board(state)
    print("\n🏁 Game Over!")
    
    if env.winner == 1:
        print("🤖 AI wins! Better luck next time!")
    elif env.winner == -1:
        print("🎉 Congratulations! You win!")
    else:
        print("🤝 It's a tie!")
    
    return env.winner


def main():
    """
    Main function with play again loop and statistics tracking.
    """
    print("🎯 Tic-Tac-Toe AI Challenge")
    print("=" * 40)
    print("Test your skills against our hybrid AI!")
    print("The AI uses advanced reinforcement learning techniques.")
    print("Can you beat it? 🤔")
    
    stats = {"wins": 0, "losses": 0, "ties": 0}
    
    while True:
        result = play_game()
        
        # Update stats
        if result == 1:
            stats["losses"] += 1
        elif result == -1:
            stats["wins"] += 1
        else:
            stats["ties"] += 1
        
        # Show stats
        total_games = sum(stats.values())
        print("\n📊 Your Stats:")
        print(f"Games Played: {total_games}")
        print(f"Wins: {stats['wins']} ({(stats['wins']/total_games)*100:.1f}%)")
        print(f"Losses: {stats['losses']} ({(stats['losses']/total_games)*100:.1f}%)")
        print(f"Ties: {stats['ties']} ({(stats['ties']/total_games)*100:.1f}%)")
        
        # Performance assessment
        win_rate = (stats['wins'] / total_games) * 100
        if win_rate >= 50:
            print("🌟 You're doing great! Keep it up!")
        elif win_rate >= 25:
            print("👍 Good performance! The AI is quite challenging.")
        else:
            print("💪 Don't give up! The AI has been trained extensively.")
        
        # Ask to play again
        play_again = input("\nPlay again? (y/n): ").lower()
        if play_again != 'y':
            print("\nThanks for playing! 👋")
            print("The AI was trained using a hybrid Q-Learning + Deep Q-Network approach.")
            print("Feel free to train your own AI or explore the code!")
            break


if __name__ == "__main__":
    main() 