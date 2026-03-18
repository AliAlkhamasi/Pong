# Pong – RL Self Play 🎮

A Pong clone written in **Python** using **Pygame**, featuring two AI agents trained against each other via **Deep Q-Learning (DQN)**.  
Originally built as a Pygame practice project, extended with reinforcement learning so the agents improve every time you train them.

## Features
- Two DQN agents that learn to play against each other
- Persistent training – models are saved and improve across sessions
- Custom background and ball assets
- Score counter that persists across rounds
- Adjustable paddle speed, ball speed, and training hyperparameters

## How it works
On first launch the agents train from scratch (~30 seconds, 800 episodes).  
After training, model weights are saved to `agent_left.pth` and `agent_right.pth`.  
On subsequent launches you can choose to **continue training** (agents get better) or jump straight to **watch mode**.

Pre-trained weights are included in the repo – clone and play immediately.

## Controls (watch mode)
| Key | Action |
|-----|--------|
| **T** | Continue training (on startup) |
| **W** | Watch mode (on startup) |
| **R** | New game + reset score |
| **Q / ESC** | Quit |

## How to Run
1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   venv\Scripts\activate   # Windows
   pip install pygame torch
   ```
2. Run:
   ```
   python pong_rl.py
   ```

## Requirements
- Python 3.8+
- pygame
- torch