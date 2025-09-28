import pygame
import sys

pygame.init()

window_w, window_h = 800, 600
display_surface = pygame.display.set_mode((window_w, window_h))
pygame.display.set_caption("PONG")

"Colors"
shade_snow = (255, 255, 255)
shade_ink = (0, 0, 0)

"Paddles"
bar_w, bar_h = 10, 100
bar_velocity = 7

bar_left = pygame.Rect(50, window_h//2 - bar_h//2, bar_w, bar_h)
bar_right = pygame.Rect(window_w - 50 - bar_w, window_h//2 - bar_h//2, bar_w, bar_h)

"Ball"
orb_diameter = 20

orb = pygame.Rect(window_w//2 - orb_diameter//2, window_h//2 - orb_diameter//2, orb_diameter, orb_diameter)
orb_velocity_x = 5
orb_velocity_y = 5

"Score"
score_left = 0
score_right = 0
score_font = pygame.font.SysFont("Arial", 40)

"Ball and arena"
arena = pygame.image.load("background pong.png")
arena = pygame.transform.scale(arena,(window_w, window_h))
ball = pygame.image.load("boll för pong.webp")
ball = pygame.transform.scale(ball,(orb_diameter, orb_diameter))

"Main loop"
game_timer = pygame.time.Clock()
game_active = True
while game_active:
    display_surface.blit(arena,(0,0))
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            game_active = False

    keymap = pygame.key.get_pressed()
    "Left paddle and right paddle"
    if keymap[pygame.K_w] and bar_left.top > 0:
        bar_left.y -= bar_velocity
    if keymap[pygame.K_s] and bar_left.bottom < window_h:
        bar_left.y += bar_velocity
    if keymap[pygame.K_UP] and bar_right.top > 0:
        bar_right.y -= bar_velocity
    if keymap[pygame.K_DOWN] and bar_right.bottom < window_h:
        bar_right.y += bar_velocity

    "Ball movement"
    orb.x += orb_velocity_x
    orb.y += orb_velocity_y

    "Bounce off walls and paddles"
    if orb.top <= 0 or orb.bottom >= window_h:
        orb_velocity_y *= -1
    if orb.colliderect(bar_left) or orb.colliderect(bar_right):
        orb_velocity_x *= -1

    "updating score"
    if orb.left <= 0:
        score_right += 1
        orb.center = (window_w//2, window_h//2)
        orb_velocity_x *= -1
    if orb.right >= window_w:
        score_left += 1
        orb.center = (window_w//2, window_h//2)
        orb_velocity_x *= -1

    "Draw left paddle, right paddle, ball and center line"
    pygame.draw.rect(display_surface, shade_snow, bar_left)
    pygame.draw.rect(display_surface, shade_snow, bar_right)
    display_surface.blit(ball,orb)
    pygame.draw.aaline(display_surface, shade_snow, (window_w//2, 0), (window_w//2, window_h))

    "Draw score"
    score_render = score_font.render(f"{score_left}   {score_right}", True, shade_snow)
    display_surface.blit(score_render, (window_w//2 - score_render.get_width()//2, 20))

    "display update"
    pygame.display.flip()
    game_timer.tick(60)

pygame.quit()
sys.exit()