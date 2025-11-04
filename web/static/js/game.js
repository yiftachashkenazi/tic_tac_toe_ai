// Tic-Tac-Toe AI Game Controller
class TicTacToeGame {
    constructor() {
        this.socket = null;
        this.gameId = null;
        this.board = Array(9).fill('');
        this.gameOver = false;
        this.isPlayerTurn = true;
        this.difficulty = 'hard';

        // Stats
        this.stats = {
            wins: 0,
            losses: 0,
            draws: 0,
            gamesPlayed: 0
        };

        this.initializeUI();
        this.connectWebSocket();
        this.loadStats();
    }

    initializeUI() {
        // Get DOM elements
        this.cells = document.querySelectorAll('.cell');
        this.newGameBtn = document.getElementById('new-game-btn');
        this.difficultySelect = document.getElementById('difficulty');
        this.gameMessage = document.getElementById('game-message');
        this.modal = document.getElementById('game-over-modal');
        this.playAgainBtn = document.getElementById('play-again-btn');
        this.connectionStatus = document.getElementById('connection-status');

        // Add event listeners
        this.cells.forEach((cell, index) => {
            cell.addEventListener('click', () => this.handleCellClick(index));
        });

        this.newGameBtn.addEventListener('click', () => this.newGame());
        this.playAgainBtn.addEventListener('click', () => {
            this.closeModal();
            this.newGame();
        });

        this.difficultySelect.addEventListener('change', (e) => {
            this.difficulty = e.target.value;
        });

        // Keyboard shortcut for new game (N key)
        document.addEventListener('keydown', (e) => {
            if (e.key.toLowerCase() === 'n' && !this.modal.classList.contains('active')) {
                this.newGame();
            }
        });
    }

    connectWebSocket() {
        this.socket = io();

        this.socket.on('connect', () => {
            console.log('✓ Connected to server');
            this.updateConnectionStatus(true);
            this.showMessage('🟢 Connected to AI server');
        });

        this.socket.on('disconnect', () => {
            console.log('✗ Disconnected from server');
            this.updateConnectionStatus(false);
            this.showMessage('🔴 Disconnected from server');
        });

        this.socket.on('connected', (data) => {
            console.log('Server message:', data.message);
        });

        this.socket.on('game_created', (data) => {
            console.log('Game created:', data);
            this.gameId = data.game_id;
            this.board = data.board;
            this.renderBoard();
        });

        this.socket.on('move_made', (data) => {
            console.log('Move made:', data);
            this.board = data.board;
            this.renderBoard();

            if (data.game_over) {
                this.handleGameOver(data.winner);
            } else if (data.player === 'X') {
                // AI just moved, now player's turn
                this.setPlayerTurn(true);
            }
        });

        this.socket.on('error', (data) => {
            console.error('Game error:', data);
            this.showMessage(`❌ Error: ${data.message}`, 'error');
        });
    }

    updateConnectionStatus(connected) {
        if (connected) {
            this.connectionStatus.classList.add('online');
            this.connectionStatus.innerHTML = '<span class="dot"></span> ONLINE';
        } else {
            this.connectionStatus.classList.remove('online');
            this.connectionStatus.innerHTML = '<span class="dot"></span> OFFLINE';
        }
    }

    async newGame() {
        // Reset game state
        this.board = Array(9).fill('');
        this.gameOver = false;
        this.isPlayerTurn = true;
        this.renderBoard();
        this.setPlayerTurn(true);

        // Disable button during setup
        this.newGameBtn.disabled = true;
        this.showMessage('🎲 Starting new game...');

        try {
            const response = await fetch('/api/game/new', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ difficulty: this.difficulty })
            });

            const data = await response.json();

            if (data.game_id) {
                this.gameId = data.game_id;
                this.board = data.board;
                this.renderBoard();

                const difficultyName = this.difficulty.toUpperCase();
                const difficultyEmoji = {
                    'easy': '🟢',
                    'medium': '🟡',
                    'hard': '🔴'
                }[this.difficulty];

                this.showMessage(`${difficultyEmoji} Game started! ${difficultyName} mode. Your turn!`);
            }
        } catch (error) {
            console.error('Error creating game:', error);
            this.showMessage('❌ Failed to start game. Please try again.', 'error');
        } finally {
            this.newGameBtn.disabled = false;
        }
    }

    async handleCellClick(index) {
        // Check if move is valid
        if (this.gameOver || !this.isPlayerTurn || this.board[index] !== '') {
            return;
        }

        if (!this.gameId) {
            this.showMessage('⚠️ Please start a new game first!');
            return;
        }

        // Disable player turn immediately
        this.setPlayerTurn(false);
        this.showMessage('🤖 AI is thinking...');

        try {
            const response = await fetch(`/api/game/${this.gameId}/move`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ position: index })
            });

            const data = await response.json();

            if (data.success) {
                this.board = data.board;
                this.renderBoard();

                if (data.game_over) {
                    this.handleGameOver(data.winner);
                } else {
                    this.setPlayerTurn(true);
                    this.showMessage('🎯 Your turn!');
                }
            } else {
                this.showMessage(`❌ ${data.error}`, 'error');
                this.setPlayerTurn(true);
            }
        } catch (error) {
            console.error('Error making move:', error);
            this.showMessage('❌ Failed to make move. Please try again.', 'error');
            this.setPlayerTurn(true);
        }
    }

    renderBoard() {
        this.cells.forEach((cell, index) => {
            const value = this.board[index];

            // Clear previous state
            cell.classList.remove('x', 'o', 'filled');

            if (value === 'X') {
                cell.textContent = '❌';
                cell.classList.add('x', 'filled');
            } else if (value === 'O') {
                cell.textContent = '⭕';
                cell.classList.add('o', 'filled');
            } else {
                cell.textContent = '';
            }
        });
    }

    handleGameOver(winner) {
        this.gameOver = true;
        this.isPlayerTurn = false;
        this.stats.gamesPlayed++;

        let modalIcon = '🎉';
        let modalTitle = 'Game Over!';
        let modalMessage = '';
        let messageText = '';

        if (winner === 'O') {
            // Player won
            this.stats.wins++;
            modalIcon = '🎉';
            modalTitle = 'YOU WIN!';
            modalMessage = 'Congratulations! You beat the AI!';
            messageText = '🎉 You won!';
            this.highlightWinningCells();
        } else if (winner === 'X') {
            // AI won
            this.stats.losses++;
            modalIcon = '🤖';
            modalTitle = 'AI WINS!';
            modalMessage = 'The AI outsmarted you this time. Try again!';
            messageText = '🤖 AI won!';
            this.highlightWinningCells();
        } else {
            // Draw
            this.stats.draws++;
            modalIcon = '🤝';
            modalTitle = "IT'S A DRAW!";
            modalMessage = 'Good game! Nobody won this time.';
            messageText = '🤝 Draw!';
        }

        this.showMessage(messageText);
        this.updateStats();
        this.saveStats();

        // Show modal after a short delay
        setTimeout(() => {
            this.showModal(modalIcon, modalTitle, modalMessage);
        }, 1000);
    }

    highlightWinningCells() {
        // Check all possible winning combinations
        const winPatterns = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8], // Rows
            [0, 3, 6], [1, 4, 7], [2, 5, 8], // Columns
            [0, 4, 8], [2, 4, 6]              // Diagonals
        ];

        for (const pattern of winPatterns) {
            const [a, b, c] = pattern;
            if (this.board[a] &&
                this.board[a] === this.board[b] &&
                this.board[a] === this.board[c]) {
                // Highlight winning cells
                this.cells[a].classList.add('winning');
                this.cells[b].classList.add('winning');
                this.cells[c].classList.add('winning');
                break;
            }
        }
    }

    setPlayerTurn(isPlayerTurn) {
        this.isPlayerTurn = isPlayerTurn;
        const playerTurnEl = document.getElementById('player-turn');
        const aiTurnEl = document.getElementById('ai-turn');

        if (isPlayerTurn) {
            playerTurnEl.classList.add('active');
            aiTurnEl.classList.remove('active');
        } else {
            playerTurnEl.classList.remove('active');
            aiTurnEl.classList.add('active');
        }
    }

    showMessage(message, type = 'info') {
        this.gameMessage.textContent = message;

        if (type === 'error') {
            this.gameMessage.style.borderColor = 'var(--danger)';
            this.gameMessage.style.background = 'rgba(255, 0, 85, 0.1)';
        } else {
            this.gameMessage.style.borderColor = 'var(--neon-cyan)';
            this.gameMessage.style.background = 'rgba(0, 255, 255, 0.1)';
        }
    }

    showModal(icon, title, message) {
        document.getElementById('modal-icon').textContent = icon;
        document.getElementById('modal-title').textContent = title;
        document.getElementById('modal-message').textContent = message;
        this.modal.classList.add('active');
    }

    closeModal() {
        this.modal.classList.remove('active');
    }

    updateStats() {
        document.getElementById('player-wins').textContent = this.stats.wins;
        document.getElementById('player-losses').textContent = this.stats.losses;
        document.getElementById('player-draws').textContent = this.stats.draws;
        document.getElementById('games-played').textContent = this.stats.gamesPlayed;

        // Calculate win rate
        if (this.stats.gamesPlayed > 0) {
            const winRate = ((this.stats.wins / this.stats.gamesPlayed) * 100).toFixed(1);
            document.getElementById('win-rate').textContent = `${winRate}%`;
        }
    }

    saveStats() {
        localStorage.setItem('tictactoe_stats', JSON.stringify(this.stats));
    }

    loadStats() {
        const savedStats = localStorage.getItem('tictactoe_stats');
        if (savedStats) {
            try {
                this.stats = JSON.parse(savedStats);
                this.updateStats();
            } catch (error) {
                console.error('Error loading stats:', error);
            }
        }
    }
}

// Initialize game when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    console.log('🎮 Initializing Tic-Tac-Toe AI...');
    const game = new TicTacToeGame();

    // Make game instance global for debugging
    window.game = game;

    console.log('✓ Game initialized! Press "N" for new game.');
});
