# Technical Architecture: Hybrid Tic-Tac-Toe AI

This document provides a detailed technical overview of the hybrid Tic-Tac-Toe AI system architecture, including design decisions, implementation details, and system components.

## 🏗️ System Overview

The hybrid Tic-Tac-Toe AI system consists of three main components:
1. **Game Environment**: Manages game state and rules
2. **Hybrid Agent**: Combines Q-Learning and DQN approaches
3. **Training Pipeline**: Orchestrates the learning process

## 🎮 Game Environment

### TicTacToe Class
```python
class TicTacToe:
    def __init__(self, size: int = 3)
    def reset(self) -> np.ndarray
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]
    def available_moves(self) -> List[int]
    def _check_game_over(self)
```

### State Representation
- **Board State**: 9-dimensional numpy array
- **Values**: 0 (empty), 1 (X), -1 (O)
- **Player Encoding**: 1 for X (first), -1 for O (second)
- **Position Mapping**: Linear indexing (0-8) for 3x3 board

### Game Logic
1. **Move Validation**: Ensures legal moves only
2. **Win Detection**: Checks rows, columns, diagonals
3. **State Management**: Maintains current player and game status
4. **Reward System**: Delayed rewards at game end

## 🤖 Hybrid Agent Architecture

### BaseAgent Interface
```python
class BaseAgent:
    def act(self, state, available): ...
    def remember(self, *args): ...
    def replay(self): ...
```

### HybridQAgent Implementation

#### Core Components
1. **Q-Table**: `defaultdict(lambda: np.zeros(action_size))`
2. **Neural Network**: TensorFlow/Keras Sequential model
3. **Experience Memory**: `deque(maxlen=memory_size)`
4. **Learning Parameters**: Configurable hyperparameters

#### State Management
```python
def _state_to_key(self, state):
    return tuple(state.astype(int))
```

#### Neural Network Architecture
```python
model = models.Sequential([
    layers.Dense(64, input_dim=9, activation="relu"),
    layers.Dropout(0.1),
    layers.Dense(32, activation="relu"),
    layers.Dense(9, activation="linear")
])
```

### Learning Phases

#### Phase 1: Q-Learning
- **Duration**: 2,000,000 episodes
- **Method**: Table-based Q-value updates
- **Exploration**: Epsilon-greedy (1.0 → 0.01)
- **Update Rule**: Bellman equation

#### Phase 2: DQN
- **Duration**: 10,000 episodes
- **Method**: Neural network with experience replay
- **Exploration**: Epsilon-greedy (0.5 → 0.01)
- **Training**: Mini-batch gradient descent

## 🔄 Training Pipeline

### Self-Play Training
```python
def play_game(agent_x: BaseAgent, agent_o: BaseAgent, env: TicTacToe):
    state = env.reset()
    history = []
    
    while not env.done:
        agent = agent_x if env.current_player == 1 else agent_o
        action = agent.act(state, env.available_moves())
        history.append((state.copy(), action, env.current_player))
        state, _, done, _ = env.step(action)
    
    # Assign delayed rewards
    assign_final_rewards(history, env.winner)
```

### Experience Management
1. **Storage**: Circular buffer for experiences
2. **Sampling**: Random mini-batch selection
3. **Replay**: Periodic training on stored experiences
4. **Cleanup**: Automatic memory management

### Reward System
- **Win**: +1 reward
- **Loss**: -1 reward
- **Tie**: 0 reward
- **Timing**: Rewards assigned at game end only

## 🧠 Neural Network Details

### Architecture Design
- **Input Layer**: 9 neurons (board state)
- **Hidden Layer 1**: 64 neurons with ReLU + Dropout(0.1)
- **Hidden Layer 2**: 32 neurons with ReLU
- **Output Layer**: 9 neurons (Q-values)

### Optimization Features
- **Optimizer**: Adam with learning rate 5e-3
- **Loss Function**: Mean Squared Error (MSE)
- **XLA Compilation**: `jit_compile=True` for speed
- **Batch Processing**: Efficient memory usage

### Training Process
```python
def replay(self):
    if len(self.memory) < self.batch_size:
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
    
    self.model.train_on_batch(states, targets)
```

## 🧪 Testing Framework

### TestAgent Class
```python
class TestAgent(BaseAgent):
    def __init__(self, model_path: str = None, q_table: dict = None):
        # Load trained model or Q-table
        # Fallback to random if no model available
```

### Evaluation Metrics
1. **Win Rate**: Percentage of games won
2. **Draw Rate**: Percentage of tied games
3. **Loss Rate**: Percentage of games lost
4. **Statistical Significance**: 10,000+ test games

### Testing Protocol
1. **Model Loading**: Automatic path resolution
2. **Performance Testing**: Against random opponent
3. **Statistical Analysis**: Confidence intervals
4. **Human Testing**: Interactive gameplay

## 📊 Performance Optimization

### Memory Management
- **Experience Buffer**: Fixed-size circular buffer
- **Batch Processing**: Efficient tensor operations
- **Garbage Collection**: Automatic cleanup
- **Memory Monitoring**: Usage tracking

### Computational Efficiency
- **XLA Compilation**: Accelerated operations
- **Batch Prediction**: Single forward pass for multiple states
- **Selective Replay**: Every 4 steps for efficiency
- **Early Stopping**: Game termination detection

### Training Optimization
- **Learning Rate Scheduling**: Adaptive rates per phase
- **Epsilon Decay**: Phase-specific exploration strategies
- **Experience Prioritization**: Balanced sampling
- **Model Checkpointing**: Regular saves

## 🔧 Configuration Management

### Hyperparameters
```python
# Q-Learning Phase
q_learning_episodes = 2_000_000
learning_rate = 0.6
epsilon = 1.0
epsilon_decay = 0.9
gamma = 0.96

# DQN Phase
dnn_episodes = 10_000
dnn_lr = 5e-3
batch_size = 128
memory_size = 20_000
```

### Model Configuration
- **Architecture**: Configurable layer sizes
- **Activation Functions**: ReLU for hidden, linear for output
- **Regularization**: Dropout for overfitting prevention
- **Optimization**: Adam with configurable parameters

## 🚀 Deployment Architecture

### File Structure
```
tic_tac_toe_ai_portfolio/
├── src/
│   ├── environment.py      # Game environment
│   ├── train_hybrid_agent.py # Training script
│   └── play_against_ai.py  # Interactive game
├── tests/
│   └── test_agent.py       # Performance testing
├── models/
│   └── hybrid_agent_optimized.keras # Trained model
└── docs/
    ├── training_guide.md   # Training documentation
    └── architecture.md     # This file
```

### Model Persistence
- **Format**: Keras HDF5 (.keras)
- **Size**: ~50KB (compressed)
- **Loading**: Automatic path resolution
- **Fallback**: Random agent if model unavailable

### User Interface
- **ASCII Art**: Beautiful board representation
- **Input Validation**: Robust move checking
- **Statistics Tracking**: Win/loss/draw percentages
- **Error Handling**: Graceful failure recovery

## 🔍 System Monitoring

### Training Metrics
- **Episode Progress**: Real-time updates
- **Win Rate Tracking**: Performance monitoring
- **Epsilon Decay**: Exploration visualization
- **Memory Usage**: Resource monitoring

### Performance Metrics
- **Inference Speed**: Move selection time
- **Memory Efficiency**: RAM usage
- **Accuracy**: Win rate against benchmarks
- **Reliability**: Error rate and recovery

## 🔮 Future Architecture

### Scalability Considerations
- **Larger Boards**: Extensible to NxN grids
- **Multi-Player**: Support for more players
- **Time Constraints**: Move time limits
- **Network Play**: Distributed training

### Enhancement Opportunities
- **Double DQN**: Reduce overestimation
- **Prioritized Replay**: Focus on important experiences
- **Dueling Networks**: Value/advantage separation
- **Multi-Agent**: Competitive training

---

This architecture demonstrates a robust, scalable approach to game AI development using modern reinforcement learning techniques. 