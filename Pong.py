import pygame
import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

# Hyperparameters
LEARNING_RATE  = 1e-3
GAMMA          = 0.99
EPSILON_START  = 1.0
EPSILON_END    = 0.05
EPSILON_DECAY  = 0.9997
BATCH_SIZE     = 64
MEMORY_SIZE    = 20_000
TRAIN_EPISODES = 800
TARGET_UPDATE  = 10
MAX_STEPS      = 1_500   # max steps per episode before forced reset

# Game constants 
window_w, window_h = 800, 600
bar_w,    bar_h    = 10, 100
bar_velocity       = 7
orb_diameter       = 20
FPS                = 60

shade_snow = (255, 255, 255)
shade_ink  = (0,   0,   0  )


#  Neural network
class QNet(nn.Module):
    def __init__(self, state_dim: int = 6, action_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128,       128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


#  Replay buffer
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, n: int):
        return random.sample(self.buf, n)

    def __len__(self):
        return len(self.buf)


#  DQN agent
class DQNAgent:
    def __init__(self):
        self.epsilon    = EPSILON_START
        self.policy_net = QNet()
        self.target_net = QNet()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer  = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.memory     = ReplayBuffer(MEMORY_SIZE)
        self.loss_fn    = nn.SmoothL1Loss()   # Huber – more stable than MSE

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0)
            return int(self.policy_net(t).argmax())

    def train_step(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = self.memory.sample(BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)

        s  = torch.FloatTensor(np.array(states))
        a  = torch.LongTensor(actions)
        r  = torch.FloatTensor(rewards)
        ns = torch.FloatTensor(np.array(next_states))
        d  = torch.FloatTensor(dones)

        current_q = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze()
        with torch.no_grad():
            next_q   = self.target_net(ns).max(1)[0]
            target_q = r + GAMMA * next_q * (1 - d)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


#  Pong environment 
class PongEnv:
    def reset(self):
        self.bar_left_y  = window_h // 2 - bar_h // 2
        self.bar_right_y = window_h // 2 - bar_h // 2
        self.orb_x = float(window_w // 2)
        self.orb_y = float(window_h // 2)
        self.orb_vx = 5.0 * random.choice([-1, 1])
        self.orb_vy = random.uniform(-5, 5)
        self.score_left  = 0
        self.score_right = 0
        return self._state()

    # State for the LEFT agent (6 normalised floats).
    # The RIGHT agent receives a mirrored version so both learn
    # the same "my side / opponent side" perspective.
    def _state(self) -> np.ndarray:
        return np.array([
            self.orb_x  / window_w,
            self.orb_y  / window_h,
            self.orb_vx / 10.0,
            self.orb_vy / 10.0,
            self.bar_left_y  / window_h,
            self.bar_right_y / window_h,
        ], dtype=np.float32)

    @staticmethod
    def _mirror(state: np.ndarray) -> np.ndarray:
        """Flip perspective so right agent sees it as if it were left."""
        s = state.copy()
        s[0] =  1.0 - state[0]   # mirror ball x
        s[2] = -state[2]          # flip ball vx direction
        s[4] =  state[5]          # my paddle  (right → left slot)
        s[5] =  state[4]          # opp paddle
        return s

    def step(self, action_left: int, action_right: int):
        # Move paddles
        if action_left == 1 and self.bar_left_y > 0:
            self.bar_left_y -= bar_velocity
        elif action_left == 2 and self.bar_left_y + bar_h < window_h:
            self.bar_left_y += bar_velocity

        if action_right == 1 and self.bar_right_y > 0:
            self.bar_right_y -= bar_velocity
        elif action_right == 2 and self.bar_right_y + bar_h < window_h:
            self.bar_right_y += bar_velocity

        # Move ball
        self.orb_x += self.orb_vx
        self.orb_y += self.orb_vy

        reward_left = reward_right = 0.0
        done = False

        # Top / bottom wall
        if self.orb_y <= 0:
            self.orb_y = 0
            self.orb_vy = abs(self.orb_vy)
        elif self.orb_y + orb_diameter >= window_h:
            self.orb_y = window_h - orb_diameter
            self.orb_vy = -abs(self.orb_vy)

        # Paddle rects (only needed for collision)
        orb_r   = pygame.Rect(int(self.orb_x), int(self.orb_y), orb_diameter, orb_diameter)
        left_r  = pygame.Rect(50,                    self.bar_left_y,  bar_w, bar_h)
        right_r = pygame.Rect(window_w - 50 - bar_w, self.bar_right_y, bar_w, bar_h)

        if orb_r.colliderect(left_r) and self.orb_vx < 0:
            self.orb_vx = abs(self.orb_vx) * 1.02      # slight speed-up
            hit = (self.orb_y + orb_diameter / 2 - self.bar_left_y) / bar_h
            self.orb_vy = (hit - 0.5) * 12
            reward_left = 0.2

        if orb_r.colliderect(right_r) and self.orb_vx > 0:
            self.orb_vx = -abs(self.orb_vx) * 1.02
            hit = (self.orb_y + orb_diameter / 2 - self.bar_right_y) / bar_h
            self.orb_vy = (hit - 0.5) * 12
            reward_right = 0.2

        # Clamp ball speed so it doesn't get ridiculous
        speed = (self.orb_vx**2 + self.orb_vy**2) ** 0.5
        if speed > 14:
            self.orb_vx *= 14 / speed
            self.orb_vy *= 14 / speed

        # Scoring
        if self.orb_x <= 0:
            reward_left, reward_right = -1.0, 1.0
            self.score_right += 1
            done = True
        elif self.orb_x + orb_diameter >= window_w:
            reward_left, reward_right = 1.0, -1.0
            self.score_left += 1
            done = True

        return self._state(), reward_left, reward_right, done



#  Training
def train(env: PongEnv, agent_l: DQNAgent, agent_r: DQNAgent,
          surface: pygame.Surface, font: pygame.font.Font):

    print("Training…  (this takes ~30 s)")
    wins_l = wins_r = 0

    for ep in range(TRAIN_EPISODES):
        # Keep pygame alive so the OS doesn't think it's frozen
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

        state = env.reset()
        for _ in range(MAX_STEPS):
            s_l = state
            s_r = PongEnv._mirror(state)

            a_l = agent_l.select_action(s_l)
            a_r = agent_r.select_action(s_r)

            ns, r_l, r_r, done = env.step(a_l, a_r)

            ns_r = PongEnv._mirror(ns)

            agent_l.memory.push(s_l, a_l, r_l, ns, float(done))
            agent_r.memory.push(s_r, a_r, r_r, ns_r, float(done))

            agent_l.train_step()
            agent_r.train_step()

            state = ns
            if done:
                if r_l > 0: wins_l += 1
                else:        wins_r += 1
                break

        if ep % TARGET_UPDATE == 0:
            agent_l.update_target()
            agent_r.update_target()

        # Progress bar every ~5 episodes
        if ep % 5 == 0:
            surface.fill(shade_ink)
            pct  = (ep + 1) / TRAIN_EPISODES
            bar_rect_bg = pygame.Rect(100, 270, 600, 30)
            bar_rect_fg = pygame.Rect(100, 270, int(600 * pct), 30)
            pygame.draw.rect(surface, (60, 60, 60), bar_rect_bg)
            pygame.draw.rect(surface, (80, 200, 120), bar_rect_fg)

            txt = font.render(
                f"Training…  episode {ep+1}/{TRAIN_EPISODES}   "
                f"ε={agent_l.epsilon:.3f}   L:{wins_l}  R:{wins_r}",
                True, shade_snow)
            surface.blit(txt, (window_w//2 - txt.get_width()//2, 220))
            pygame.display.flip()

    print(f"Done!  L wins: {wins_l}  R wins: {wins_r}")



#  Prompt: retrain or watch
def _ask_retrain(surface: pygame.Surface, font: pygame.font.Font) -> bool:
    clock = pygame.time.Clock()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_t:
                    return True
                if event.key == pygame.K_w:
                    return False

        surface.fill(shade_ink)
        lines = [
            "Sparade modeller hittades!",
            "",
            "T  –  fortsätt träna (blir bättre)",
            "W  –  watch-mode direkt",
        ]
        for i, line in enumerate(lines):
            txt = font.render(line, True, shade_snow)
            surface.blit(txt, (window_w//2 - txt.get_width()//2, 220 + i * 36))
        pygame.display.flip()
        clock.tick(30)


#  Main
def main():
    pygame.init()
    display_surface = pygame.display.set_mode((window_w, window_h))
    pygame.display.set_caption("PONG  –  RL Self-Play")

    score_font = pygame.font.SysFont("Arial", 40)
    info_font  = pygame.font.SysFont("Arial", 18)
    train_font = pygame.font.SysFont("Arial", 22)

    # Load your custom assets (graceful fallback if not found)
    try:
        arena = pygame.image.load("background pong.png")
        arena = pygame.transform.scale(arena, (window_w, window_h))
    except FileNotFoundError:
        arena = None

    try:
        ball_img = pygame.image.load("boll för pong.webp")
        ball_img = pygame.transform.scale(ball_img, (orb_diameter, orb_diameter))
    except FileNotFoundError:
        ball_img = None

    env     = PongEnv()
    agent_l = DQNAgent()
    agent_r = DQNAgent()

    MODEL_L = "agent_left.pth"
    MODEL_R = "agent_right.pth"

    models_exist = os.path.exists(MODEL_L) and os.path.exists(MODEL_R)

    if models_exist:
        agent_l.policy_net.load_state_dict(torch.load(MODEL_L))
        agent_l.target_net.load_state_dict(torch.load(MODEL_L))
        agent_r.policy_net.load_state_dict(torch.load(MODEL_R))
        agent_r.target_net.load_state_dict(torch.load(MODEL_R))
        print("Laddade sparade modeller.")

        # Ask user: continue training or just watch?
        do_train = _ask_retrain(display_surface, train_font)
    else:
        print("Inga sparade modeller hittades – tränar från scratch.")
        do_train = True

    if do_train:
        train(env, agent_l, agent_r, display_surface, train_font)
        torch.save(agent_l.policy_net.state_dict(), MODEL_L)
        torch.save(agent_r.policy_net.state_dict(), MODEL_R)
        print(f"Modeller sparade → {MODEL_L}, {MODEL_R}")

    # Greedy from here on
    agent_l.epsilon = 0.0
    agent_r.epsilon = 0.0

    #Watch mode
    state       = env.reset()
    game_timer  = pygame.time.Clock()
    game_active = True
    total_left  = 0
    total_right = 0

    while game_active:
        # Background
        if arena:
            display_surface.blit(arena, (0, 0))
        else:
            display_surface.fill(shade_ink)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                game_active = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    state = env.reset()
                    total_left  = 0
                    total_right = 0
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    game_active = False

        # Agent decisions
        a_l = agent_l.select_action(state)
        a_r = agent_r.select_action(PongEnv._mirror(state))

        state, _, _, done = env.step(a_l, a_r)

        if done:
            total_left  += env.score_left
            total_right += env.score_right
            pygame.time.delay(400)
            state = env.reset()

        #Draw
        bar_left_rect  = pygame.Rect(50,                    env.bar_left_y,  bar_w, bar_h)
        bar_right_rect = pygame.Rect(window_w - 50 - bar_w, env.bar_right_y, bar_w, bar_h)
        orb_rect       = pygame.Rect(int(env.orb_x), int(env.orb_y), orb_diameter, orb_diameter)

        pygame.draw.rect(display_surface, shade_snow, bar_left_rect)
        pygame.draw.rect(display_surface, shade_snow, bar_right_rect)

        if ball_img:
            display_surface.blit(ball_img, orb_rect)
        else:
            pygame.draw.ellipse(display_surface, shade_snow, orb_rect)

        # Centre line
        pygame.draw.aaline(display_surface, shade_snow,
                           (window_w//2, 0), (window_w//2, window_h))

        # Score
        score_render = score_font.render(
            f"{total_left}   {total_right}", True, shade_snow)
        display_surface.blit(score_render,
                             (window_w//2 - score_render.get_width()//2, 20))

        # Controls hint
        hint = info_font.render("R = nytt spel  |  Q = avsluta", True, shade_snow)
        display_surface.blit(hint, (10, window_h - 28))

        pygame.display.flip()
        game_timer.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()