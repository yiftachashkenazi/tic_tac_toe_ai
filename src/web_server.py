"""
Tic-Tac-Toe AI Web Server
A Flask-based web server with WebSocket support for playing against the AI online
"""

from flask import Flask, render_template, jsonify, request, session
from flask_socketio import SocketIO, emit
import numpy as np
import os
import sys
from pathlib import Path
import secrets

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent))

from environment import TicTacToe
from train_hybrid_agent import HybridQAgent

app = Flask(__name__,
            template_folder='../web/templates',
            static_folder='../web/static')
app.config['SECRET_KEY'] = secrets.token_hex(16)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global AI agent
ai_agent = None
project_root = Path(__file__).parent.parent

def load_ai_agent():
    """Load the pre-trained AI agent"""
    global ai_agent

    agent = HybridQAgent(
        state_size=9,
        action_size=9,
        learning_rate=0.6,
        gamma=0.96,
        epsilon=0.0  # No exploration - pure exploitation
    )

    # Try to load the pre-trained model
    model_paths = [
        project_root / 'models' / 'hybrid_agent_optimized.keras',
        project_root / 'models' / 'hybrid_agent_optimized.h5'
    ]

    for model_path in model_paths:
        if model_path.exists():
            try:
                agent.model.load_weights(str(model_path))
                agent.use_dnn = True
                print(f"✓ Loaded AI model from {model_path}")
                ai_agent = agent
                return True
            except Exception as e:
                print(f"✗ Failed to load model from {model_path}: {e}")

    # Fallback to untrained agent
    print("⚠ Warning: Using untrained AI agent")
    ai_agent = agent
    return False

# Game state management
games = {}

class GameSession:
    def __init__(self, game_id, difficulty='hard'):
        self.game_id = game_id
        self.env = TicTacToe()
        self.state = self.env.reset()
        self.difficulty = difficulty
        self.game_over = False
        self.winner = None
        self.move_history = []

    def get_board_state(self):
        """Convert state to user-friendly format"""
        board = []
        for i in range(9):
            if self.state[i] == 1:
                board.append('X')
            elif self.state[i] == -1:
                board.append('O')
            else:
                board.append('')
        return board

    def make_move(self, position, player):
        """Make a move on the board"""
        if self.game_over:
            return {'success': False, 'error': 'Game is already over'}

        if not self.env.is_valid_move(position):
            return {'success': False, 'error': 'Invalid move'}

        # Make the move
        self.state, reward, done = self.env.step(position)
        self.move_history.append({'position': position, 'player': player})

        # Check if game is over
        if done:
            self.game_over = True
            if reward == 1:
                self.winner = 'X'
            elif reward == -1:
                self.winner = 'O'
            else:
                self.winner = 'draw'

        return {
            'success': True,
            'board': self.get_board_state(),
            'game_over': self.game_over,
            'winner': self.winner
        }

    def get_ai_move(self):
        """Get AI's move based on difficulty"""
        available_moves = self.env.available_moves()

        if not available_moves:
            return None

        if self.difficulty == 'easy':
            # Random moves (easy)
            move = np.random.choice(available_moves)
        elif self.difficulty == 'medium':
            # 50% optimal, 50% random
            if np.random.random() < 0.5:
                move = ai_agent.act(self.state, available_moves)
            else:
                move = np.random.choice(available_moves)
        else:  # hard
            # Always optimal
            move = ai_agent.act(self.state, available_moves)

        return move

# Web Routes
@app.route('/')
def index():
    """Serve the main game page"""
    return render_template('index.html')

@app.route('/api/game/new', methods=['POST'])
def new_game():
    """Create a new game session"""
    data = request.json or {}
    difficulty = data.get('difficulty', 'hard')

    game_id = secrets.token_hex(8)
    games[game_id] = GameSession(game_id, difficulty)

    return jsonify({
        'game_id': game_id,
        'board': games[game_id].get_board_state(),
        'difficulty': difficulty,
        'ai_loaded': ai_agent.use_dnn if ai_agent else False
    })

@app.route('/api/game/<game_id>/move', methods=['POST'])
def make_move(game_id):
    """Make a player move"""
    if game_id not in games:
        return jsonify({'success': False, 'error': 'Game not found'}), 404

    game = games[game_id]
    data = request.json
    position = data.get('position')

    if position is None or position < 0 or position > 8:
        return jsonify({'success': False, 'error': 'Invalid position'}), 400

    # Player makes move (O)
    result = game.make_move(position, 'O')

    if not result['success']:
        return jsonify(result), 400

    # If game not over, AI makes move (X)
    if not game.game_over:
        ai_position = game.get_ai_move()
        if ai_position is not None:
            ai_result = game.make_move(ai_position, 'X')
            result['ai_move'] = ai_position
            result['board'] = ai_result['board']
            result['game_over'] = ai_result['game_over']
            result['winner'] = ai_result['winner']

    return jsonify(result)

@app.route('/api/game/<game_id>/state', methods=['GET'])
def get_game_state(game_id):
    """Get current game state"""
    if game_id not in games:
        return jsonify({'success': False, 'error': 'Game not found'}), 404

    game = games[game_id]
    return jsonify({
        'board': game.get_board_state(),
        'game_over': game.game_over,
        'winner': game.winner,
        'move_history': game.move_history
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get server statistics"""
    return jsonify({
        'active_games': len(games),
        'ai_loaded': ai_agent.use_dnn if ai_agent else False,
        'model_type': 'Hybrid Q-Learning + DQN' if ai_agent else 'None'
    })

# WebSocket Events
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    emit('connected', {'message': 'Connected to Tic-Tac-Toe AI Server'})

@socketio.on('new_game')
def handle_new_game(data):
    """Handle new game request via WebSocket"""
    difficulty = data.get('difficulty', 'hard')
    game_id = secrets.token_hex(8)
    games[game_id] = GameSession(game_id, difficulty)

    emit('game_created', {
        'game_id': game_id,
        'board': games[game_id].get_board_state(),
        'difficulty': difficulty
    })

@socketio.on('make_move')
def handle_move(data):
    """Handle move via WebSocket"""
    game_id = data.get('game_id')
    position = data.get('position')

    if game_id not in games:
        emit('error', {'message': 'Game not found'})
        return

    game = games[game_id]

    # Player makes move
    result = game.make_move(position, 'O')

    if not result['success']:
        emit('error', {'message': result['error']})
        return

    emit('move_made', {
        'position': position,
        'player': 'O',
        'board': result['board']
    })

    # AI makes move if game not over
    if not game.game_over:
        ai_position = game.get_ai_move()
        if ai_position is not None:
            ai_result = game.make_move(ai_position, 'X')

            emit('move_made', {
                'position': ai_position,
                'player': 'X',
                'board': ai_result['board'],
                'game_over': ai_result['game_over'],
                'winner': ai_result['winner']
            })

def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("🎮 TIC-TAC-TOE AI WEB SERVER 🎮")
    print("="*60)

    # Load AI agent
    print("\n📦 Loading AI agent...")
    load_ai_agent()

    # Start server
    print("\n🚀 Starting web server...")
    print("\n" + "="*60)
    print("✓ Server ready!")
    print("="*60)
    print("\n🌐 Access the game at:")
    print("   → http://localhost:5000")
    print("   → http://127.0.0.1:5000")
    print("\n💡 Press Ctrl+C to stop the server\n")

    socketio.run(app, host='0.0.0.0', port=5000, debug=True, allow_unsafe_werkzeug=True)

if __name__ == '__main__':
    main()
