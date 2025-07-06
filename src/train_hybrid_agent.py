#!/usr/bin/env python3
"""
Hybrid Tic-Tac-Toe AI Training Script

This script implements a hybrid learning approach that combines Q-Learning
and Deep Q-Networks (DQN) for optimal performance in Tic-Tac-Toe.
"""

import random
import numpy as np
from collections import deque, defaultdict
from typing import List
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tqdm import tqdm
import copy
import os

from environment import TicTacToe


class BaseAgent:
    """Base class for all agents."""
    def act(self, state, available): ...
    def remember(self, *args): ...
    def replay(self): ...


class HybridQAgent(BaseAgent):
    """
    Hybrid agent that combines Q-Learning and Deep Q-Networks.
    
    This agent starts with traditional Q-Learning for fast initial learning,
    then transitions to DQN for better generalization and performance.
    """
    
    def __init__(self,
                 name: str,
                 state_size: int,
                 action_size: int,
                 learning_rate: float = 0.6,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.01,
                 epsilon_decay: float = 0.9,
                 gamma: float = 0.96,
                 dnn_lr: float = 5e-3,
                 batch_size: int = 128,
                 memory_size: int = 20_000):
        """
        Initialize the hybrid agent.
        
        Args:
            name: Agent name for identification
            state_size: Size of state vector
            action_size: Number of possible actions
            learning_rate: Q-Learning learning rate
            epsilon: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Epsilon decay factor
            gamma: Discount factor
            dnn_lr: DNN learning rate
            batch_size: DNN batch size
            memory_size: Experience replay memory size
        """
        self.name = name
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma
        self.dnn_lr = dnn_lr
        self.batch_size = batch_size
        self.total_reward = 0.0
        
        # Q-Learning phase variables
        self.q_table = defaultdict(lambda: np.zeros(action_size))
        self.use_dnn = False
        
        # DQN phase variables
        self.memory = deque(maxlen=memory_size)
        self.model = None
        self.replay_counter = 0
    
    def _state_to_key(self, state):
        """Convert state array to hashable key for Q-table."""
        return tuple(state.astype(int))
    
    def _build_model(self):
        """Build optimized DNN model for DQN phase."""
        model = models.Sequential([
            layers.Dense(64, input_dim=self.state_size, activation="relu"),
            layers.Dropout(0.1),
            layers.Dense(32, activation="relu"),
            layers.Dense(self.action_size, activation="linear")
        ])
        
        optimizer = optimizers.Adam(learning_rate=self.dnn_lr, beta_1=0.9, beta_2=0.999)
        model.compile(loss="mse", optimizer=optimizer, jit_compile=True)
        return model
    
    def switch_to_dnn(self):
        """Switch from Q-Learning to DQN phase."""
        print(f"\n🧠 {self.name} switching from Q-Learning to DQN!")
        self.use_dnn = True
        self.model = self._build_model()
        print(f"📊 Q-table has {len(self.q_table)} states learned")
        
        # Reset epsilon for DQN phase
        self.epsilon = 0.5
        self.epsilon_decay = 0.99
    
    def act(self, state: np.ndarray, available_moves: List[int]) -> int:
        """
        Choose action using current policy (Q-Learning or DQN).
        
        Args:
            state: Current game state
            available_moves: List of valid moves
            
        Returns:
            Chosen action index
        """
        if np.random.rand() < self.epsilon:
            return random.choice(available_moves)
        
        if self.use_dnn:
            # DQN action selection
            q_vals = self.model.predict(state[np.newaxis, :], verbose=0)[0]
            masked = [q if i in available_moves else -np.inf
                      for i, q in enumerate(q_vals)]
            return int(np.argmax(masked))
        else:
            # Q-Learning action selection
            state_key = self._state_to_key(state)
            q_vals = self.q_table[state_key]
            masked = [q if i in available_moves else -np.inf
                      for i, q in enumerate(q_vals)]
            return int(np.argmax(masked))
    
    def remember(self, s, a, r, s_next, done):
        """
        Store experience for learning.
        
        Args:
            s: Current state
            a: Action taken
            r: Reward received
            s_next: Next state
            done: Whether episode is done
        """
        self.total_reward += r
        
        if self.use_dnn:
            # Store experience for DQN replay
            self.memory.append((s, a, r, s_next, done))
        else:
            # Q-Learning update
            state_key = self._state_to_key(s)
            next_state_key = self._state_to_key(s_next)
            
            if done:
                target = r
            else:
                target = r + self.gamma * np.max(self.q_table[next_state_key])
            
            # Q-learning update rule
            self.q_table[state_key][a] += self.learning_rate * (target - self.q_table[state_key][a])
    
    def replay(self):
        """Perform experience replay for DQN training."""
        if not self.use_dnn or len(self.memory) < self.batch_size:
            return
        
        # Only replay every 4 steps for efficiency
        self.replay_counter += 1
        if self.replay_counter % 4 != 0:
            return
        
        minibatch = random.sample(self.memory, self.batch_size)
        states = np.array([t[0] for t in minibatch])
        actions = np.array([t[1] for t in minibatch])
        rewards = np.array([t[2] for t in minibatch])
        next_states = np.array([t[3] for t in minibatch])
        dones = np.array([t[4] for t in minibatch], dtype=np.float32)
        
        # Batch prediction for efficiency
        combined_states = np.concatenate([states, next_states])
        combined_q_values = self.model.predict_on_batch(combined_states)
        
        q_s = combined_q_values[:self.batch_size]
        q_s_next = combined_q_values[self.batch_size:]
        
        targets = q_s.copy()
        max_q_next = np.max(q_s_next, axis=1)
        targets[range(self.batch_size), actions] = rewards + self.gamma * max_q_next * (1 - dones)
        
        # Train the model
        self.model.train_on_batch(states, targets)
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


class RandomAgent(BaseAgent):
    """Random agent for training and testing."""
    def act(self, state, available):
        return random.choice(available)
    
    def remember(self, *args): 
        pass
    
    def replay(self): 
        pass


def play_game(agent_x: BaseAgent, agent_o: BaseAgent, env: TicTacToe):
    """
    Play a single game between two agents.
    
    Args:
        agent_x: Agent playing as X (first player)
        agent_o: Agent playing as O (second player)
        env: Game environment
        
    Returns:
        Winner of the game (1 for X, -1 for O, None for tie)
    """
    state = env.reset()
    history = []
    
    while not env.done:
        # Choose agent based on current player
        agent = agent_x if env.current_player == 1 else agent_o
        
        # Get action from agent
        action = agent.act(state, env.available_moves())
        
        # Store experience
        history.append((state.copy(), action, env.current_player))
        
        # Execute move
        next_state, reward, done, _ = env.step(action)
        
        # Store experience for learning (with delayed rewards)
        if len(history) > 1:
            prev_state, prev_action, prev_player = history[-2]
            agent.remember(prev_state, prev_action, 0, next_state, done)
        
        state = next_state
    
    # Assign final rewards based on game outcome
    if env.winner == 1:  # X wins
        for s, a, p in history:
            if p == 1:  # X's moves
                agent_x.remember(s, a, 1, state, True)
            else:  # O's moves
                agent_o.remember(s, a, -1, state, True)
    elif env.winner == -1:  # O wins
        for s, a, p in history:
            if p == 1:  # X's moves
                agent_x.remember(s, a, -1, state, True)
            else:  # O's moves
                agent_o.remember(s, a, 1, state, True)
    else:  # Tie
        for s, a, p in history:
            agent = agent_x if p == 1 else agent_o
            agent.remember(s, a, 0, state, True)
    
    return env.winner


def train_hybrid_agent(q_learning_episodes=2_000_000, dnn_episodes=10_000, seed=42):
    """
    Train the hybrid agent using the two-phase approach.
    
    Args:
        q_learning_episodes: Number of episodes for Q-Learning phase
        dnn_episodes: Number of episodes for DQN phase
        seed: Random seed for reproducibility
    """
    # Set random seeds
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    print("🚀 Starting Hybrid Tic-Tac-Toe AI Training")
    print("=" * 50)
    
    # Initialize environment and agents
    env = TicTacToe()
    agent_x = HybridQAgent("Agent_X", 9, 9)
    agent_o = HybridQAgent("Agent_O", 9, 9)
    
    # Phase 1: Q-Learning
    print(f"\n📚 Phase 1: Q-Learning ({q_learning_episodes:,} episodes)")
    print("-" * 40)
    
    stats = {"X_wins": 0, "O_wins": 0, "ties": 0}
    
    for episode in tqdm(range(q_learning_episodes), desc="Q-Learning Training"):
        winner = play_game(agent_x, agent_o, env)
        
        if winner == 1:
            stats["X_wins"] += 1
        elif winner == -1:
            stats["O_wins"] += 1
        else:
            stats["ties"] += 1
        
        # Progress report
        if (episode + 1) % 100_000 == 0:
            total = episode + 1
            x_wr = (stats["X_wins"] / total) * 100
            o_wr = (stats["O_wins"] / total) * 100
            tie_rate = (stats["ties"] / total) * 100
            
            print(f"\n📊 Episode {total:,}: X: {x_wr:.1f}% | O: {o_wr:.1f}% | Ties: {tie_rate:.1f}%")
            print(f"   Epsilon X: {agent_x.epsilon:.3f} | O: {agent_o.epsilon:.3f}")
    
    # Switch to DQN phase
    agent_x.switch_to_dnn()
    agent_o.switch_to_dnn()
    
    # Phase 2: DQN
    print(f"\n🧠 Phase 2: Deep Q-Network ({dnn_episodes:,} episodes)")
    print("-" * 40)
    
    stats = {"X_wins": 0, "O_wins": 0, "ties": 0}
    
    for episode in tqdm(range(dnn_episodes), desc="DQN Training"):
        winner = play_game(agent_x, agent_o, env)
        
        # Perform experience replay
        agent_x.replay()
        agent_o.replay()
        
        if winner == 1:
            stats["X_wins"] += 1
        elif winner == -1:
            stats["O_wins"] += 1
        else:
            stats["ties"] += 1
        
        # Progress report
        if (episode + 1) % 1_000 == 0:
            total = episode + 1
            x_wr = (stats["X_wins"] / total) * 100
            o_wr = (stats["O_wins"] / total) * 100
            tie_rate = (stats["ties"] / total) * 100
            
            print(f"\n📊 Episode {total:,}: X: {x_wr:.1f}% | O: {o_wr:.1f}% | Ties: {tie_rate:.1f}%")
            print(f"   Epsilon X: {agent_x.epsilon:.3f} | O: {agent_o.epsilon:.3f}")
    
    # Save the trained model
    print("\n💾 Saving trained model...")
    os.makedirs("../models", exist_ok=True)
    agent_x.model.save("../models/hybrid_agent_optimized.keras")
    print("✅ Model saved as 'models/hybrid_agent_optimized.keras'")
    
    print("\n🎉 Training completed!")
    print(f"📊 Final Q-table size: {len(agent_x.q_table)} states")
    print(f"🧠 DNN model saved and ready for testing")
    
    return agent_x, agent_o


if __name__ == "__main__":
    # Train the hybrid agent
    agent_x, agent_o = train_hybrid_agent() 