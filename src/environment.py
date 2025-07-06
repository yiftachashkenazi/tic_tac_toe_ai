#!/usr/bin/env python3
"""
Tic-Tac-Toe Environment Module

This module provides the game environment for the Tic-Tac-Toe AI training and testing.
It implements a clean, efficient game state management system.
"""

import numpy as np
from typing import List, Tuple, Dict, Any


class TicTacToe:
    """
    Tic-Tac-Toe game environment for reinforcement learning.
    
    The environment manages the game state, validates moves, and determines
    game outcomes. It provides a clean interface for AI agents to interact
    with the game.
    """
    
    def __init__(self, size: int = 3):
        """
        Initialize the Tic-Tac-Toe environment.
        
        Args:
            size: Board size (default: 3 for 3x3 board)
        """
        self.size = size
        self.reset()
    
    def reset(self) -> np.ndarray:
        """
        Reset the game to initial state.
        
        Returns:
            Initial board state as numpy array
        """
        self.board = np.zeros(self.size * self.size, dtype=np.int8)
        self.current_player = 1  # 1 for X, -1 for O
        self.done = False
        self.winner = None
        return self.board.copy()
    
    def available_moves(self) -> List[int]:
        """
        Get list of available moves (empty positions).
        
        Returns:
            List of indices where moves can be made
        """
        return [i for i, v in enumerate(self.board) if v == 0]
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute a move and return the new state.
        
        Args:
            action: Position index (0-8 for 3x3 board)
            
        Returns:
            Tuple of (new_state, reward, done, info)
            
        Raises:
            ValueError: If move is illegal (position occupied or game over)
        """
        if self.done or self.board[action] != 0:
            raise ValueError("Illegal move")
        
        # Make the move
        self.board[action] = self.current_player
        
        # Check if game is over
        self._check_game_over()
        
        # Switch players
        self.current_player *= -1
        
        # Return state information
        return self.board.copy(), 0, self.done, {}
    
    def _check_game_over(self):
        """
        Check if the game has ended and determine the winner.
        """
        s = self.size
        b = self.board.reshape(s, s)
        
        # Check all possible winning lines
        lines = list(b) + list(b.T) + [np.diag(b), np.diag(np.fliplr(b))]
        
        for line in lines:
            if abs(line.sum()) == s:
                self.done = True
                self.winner = int(np.sign(line.sum()))
                return
        
        # Check for tie (no empty positions)
        if 0 not in self.board:
            self.done = True
            self.winner = None
    
    def get_board_state(self) -> np.ndarray:
        """
        Get current board state.
        
        Returns:
            Current board as numpy array
        """
        return self.board.copy()
    
    def is_valid_move(self, action: int) -> bool:
        """
        Check if a move is valid.
        
        Args:
            action: Position index to check
            
        Returns:
            True if move is valid, False otherwise
        """
        return (0 <= action < self.size * self.size and 
                self.board[action] == 0 and 
                not self.done)
    
    def get_game_status(self) -> Dict[str, Any]:
        """
        Get current game status information.
        
        Returns:
            Dictionary with game status information
        """
        return {
            'board': self.board.copy(),
            'current_player': self.current_player,
            'done': self.done,
            'winner': self.winner,
            'available_moves': self.available_moves()
        } 