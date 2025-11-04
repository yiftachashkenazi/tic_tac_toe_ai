# Tic-Tac-Toe AI with Hybrid Learning Approach

A sophisticated Tic-Tac-Toe AI implementation using a hybrid learning approach that combines Q-Learning and Deep Q-Networks (DQN) for optimal performance.

##  Project Overview

This project demonstrates advanced reinforcement learning techniques by implementing a hybrid agent that starts with traditional Q-Learning and transitions to Deep Q-Networks for enhanced performance in the classic game of Tic-Tac-Toe.

## 🧠 Hybrid Learning Method

### Phase 1: Q-Learning Foundation
- **Traditional Q-Learning**: The agent begins with a Q-table approach
- **State-Action Mapping**: Learns optimal actions for each game state
- **Exploration Strategy**: Uses epsilon-greedy policy for balanced exploration/exploitation
- **Fast Initial Learning**: Q-Learning provides quick initial policy improvement

### Phase 2: Deep Q-Network Transition
- **Neural Network Architecture**: 64 → 32 → 9 neurons with ReLU activation
- **Experience Replay**: Stores and replays past experiences for stable learning
- **Knowledge Transfer**: Leverages Q-table insights to initialize DQN training
- **Advanced Optimization**: Uses Adam optimizer with XLA compilation for speed

### Key Advantages
- **Faster Convergence**: Q-Learning provides good initial policy
- **Better Generalization**: DNN handles unseen states more effectively
- **Scalability**: Neural network approach scales to larger state spaces
- **Robust Performance**: Combines benefits of both traditional and deep RL

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Environment   │    │   Hybrid Agent  │    │   Training      │
│                 │    │                 │    │   Pipeline      │
│ • TicTacToe     │◄──►│ • Q-Learning    │◄──►│ • Self-Play     │
│ • State Mgmt    │    │ • DQN Transition│    │ • Experience    │
│ • Move Validation│   │ • Neural Network│    │ • Optimization  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Quick Start - Web Interface 🌐 (Recommended!)

**Play in your browser with a stunning cyberpunk UI!**

1. **Start the web server**:
   ```bash
   # Option 1: Using the launch script
   ./play_online.sh

   # Option 2: Using Python directly
   python3 play_online.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://localhost:5000
   ```

3. **Enjoy the game!**
   - 🎨 Cyberpunk-themed neon UI with animations
   - ⚡ Real-time gameplay with WebSocket support
   - 🎮 Three difficulty levels: Easy, Medium, Hard
   - 📊 Live statistics and session tracking
   - 🏆 Game history and win rate tracking

### Alternative - Command Line Interface

**Option 1: Use Pre-trained Model (Recommended)**
The project includes a pre-trained hybrid agent (`hybrid_agent_optimized.keras`) that achieves >97% win rate against random players. This model is ready to use immediately!

1. **Test Performance**:
   ```bash
   python tests/test_agent.py
   ```

2. **Play Against AI**:
   ```bash
   python src/play_against_ai.py
   ```

**Option 2: Train Your Own Model**
If you want to train the AI from scratch or experiment with different parameters:

1. **Train the AI**:
   ```bash
   python src/train_hybrid_agent.py
   ```

2. **Test Performance**:
   ```bash
   python tests/test_agent.py
   ```

3. **Play Against AI**:
   ```bash
   python src/play_against_ai.py
   ```

## 📊 Training Process

### Pre-trained Model
The project includes a fully trained hybrid agent that has been trained on:
- **Q-Learning Episodes**: 2,000,000 (foundation phase)
- **DQN Episodes**: 10,000 (refinement phase)
- **Final Performance**: >97% win rate against random players

### Training Parameters (for custom training)
- **Q-Learning Episodes**: 2,000,000 (foundation phase)
- **DQN Episodes**: 10,000 (refinement phase)
- **Learning Rate**: 0.6 (Q-Learning), 5e-3 (DQN)
- **Epsilon Decay**: 0.9 (Q-Learning), 0.99 (DQN)
- **Batch Size**: 128
- **Memory Size**: 20,000 experiences

### Training Metrics
- **Win Rate**: Tracks agent performance against random opponent
- **Loss Convergence**: Monitors neural network training stability
- **Epsilon Decay**: Shows exploration vs exploitation balance
- **Memory Utilization**: Tracks experience replay efficiency

## 🧪 Testing & Evaluation

### Performance Benchmarks
- **Win Rate**: >95% against random players
- **Draw Rate**: <5% (optimal play)
- **Loss Rate**: <1% (rare edge cases)

### Test Scenarios
- **Random Opponent**: 10,000 games for statistical significance
- **Self-Play**: Agent vs itself for policy evaluation
- **Human Play**: Interactive testing with real players

## 🎮 Interactive Gameplay

### Features
- **Beautiful UI**: ASCII art board with position numbers
- **Statistics Tracking**: Win/loss/draw percentages
- **Multiple Games**: Play again functionality
- **AI Visualization**: Shows AI's move selection process

### Game Controls
```
Board Layout:
 1 │ 2 │ 3
───┼───┼───
 4 │ 5 │ 6
───┼───┼───
 7 │ 8 │ 9

Enter numbers 1-9 to make your move!
```

## 📁 Project Structure

```
tic_tac_toe_ai/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── play_online.py            # Web server launcher
├── play_online.sh            # Unix launcher script
├── src/
│   ├── train_hybrid_agent.py # Training script
│   ├── play_against_ai.py    # CLI interactive game
│   ├── web_server.py         # Flask web server
│   └── environment.py        # Game environment
├── web/
│   ├── templates/
│   │   └── index.html        # Web UI template
│   └── static/
│       ├── css/
│       │   └── style.css     # Cyberpunk styling
│       └── js/
│           └── game.js       # Game controller
├── tests/
│   └── test_agent.py         # Performance testing
├── models/
│   ├── hybrid_agent_optimized.keras  # Pre-trained model (recommended)
│   └── hybrid_agent_optimized.h5     # Alternative format
└── docs/
    ├── training_guide.md     # Detailed training docs
    └── architecture.md       # Technical architecture
```

## 🔬 Technical Details

### Neural Network Architecture
```python
Dense(64, activation='relu')     # Input layer
Dropout(0.1)                     # Regularization
Dense(32, activation='relu')     # Hidden layer
Dense(9, activation='linear')    # Output layer (Q-values)
```

### Optimization Features
- **XLA Compilation**: Accelerated training with TensorFlow XLA
- **Experience Replay**: Stabilizes learning with past experiences
- **Epsilon Decay**: Balances exploration and exploitation
- **Batch Processing**: Efficient memory usage and training

### State Representation
- **9-dimensional vector**: Each position represented as {0, 1, -1}
- **Player encoding**: 1 for X, -1 for O, 0 for empty
- **Normalized input**: Consistent state representation for neural network

## 🎯 Key Innovations

1. **Hybrid Learning**: Combines Q-Learning and DQN for optimal performance
2. **Knowledge Transfer**: Q-table insights guide DQN initialization
3. **Adaptive Exploration**: Different epsilon strategies for each phase
4. **Efficient Training**: Optimized for speed without sacrificing quality
5. **Robust Testing**: Comprehensive evaluation against multiple opponents

## 📈 Performance Results

| Metric | Q-Learning Phase | DQN Phase | Final Performance |
|--------|------------------|-----------|-------------------|
| Win Rate | 85% | 95% | 97.5% |
| Training Time | 2M episodes | 10K episodes | ~30 minutes |
| Memory Usage | Q-table | Experience Replay | Optimized |
| Generalization | Limited | Excellent | Superior |

## 🤝 Contributing

This project is designed as a portfolio piece demonstrating:
- Advanced reinforcement learning concepts
- Hybrid AI approaches
- Clean, maintainable code structure
- Comprehensive testing and documentation
- Interactive user experience

## 📄 License

This project is open source and available under the MIT License.

## Attribution
Developed by Yiftach Ashlekanzi as part of the Google × Reichman Artificial‑Intelligence & Deep‑Learning Development Program. june 2025

---

**Built with  using TensorFlow, NumPy, and Python** 