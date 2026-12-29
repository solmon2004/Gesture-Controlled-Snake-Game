"""Neon-dark arcade Pygame renderer with smooth interpolation, particles, PiP, and telemetry HUD."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import pygame

from .config import DIFFICULTY_SPECS, GameConfig, GestureConfig
from .game import SnakeEngine
from .models import Difficulty, Direction, GamePhase, GestureMode, InputSource, TrackerSnapshot
from .storage import LeaderboardEntry

# Palette (modern slate/emerald neon arcade)
BG_APP = (9, 13, 20)
BG_BOARD = (14, 20, 31)
BG_PANEL = (18, 25, 38)
GRID_LINE = (24, 34, 50)
BORDER_COLOR = (45, 62, 88)
TEXT_PRIMARY = (236, 244, 255)
TEXT_MUTED = (148, 163, 184)
ACCENT_GREEN = (52, 211, 153)
SNAKE_BODY = (16, 185, 129)
SNAKE_TAIL = (6, 120, 92)
FOOD_RED = (244, 63, 94)
FOOD_GLOW = (159, 18, 57)
BONUS_GOLD = (250, 204, 21)
OBSTACLE_FILL = (71, 85, 105)
OBSTACLE_EDGE = (100, 116, 139)
ACCENT_CYAN = (56, 189, 248)
WARN_AMBER = (245, 158, 11)


@dataclass(slots=True)
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: tuple[int, int, int]
    radius: float


class GameRenderer:
    """Renders the board, sidebar telemetry, PiP camera feed, and modal overlays."""

    HEADER_H = 62
    SIDEBAR_W = 316
    PADDING = 18

    def __init__(self, game_config: GameConfig) -> None:
        self.game_config = game_config
        self.board_w = game_config.grid_width * game_config.cell_size
        self.board_h = game_config.grid_height * game_config.cell_size
        self.win_w = self.PADDING * 3 + self.board_w + self.SIDEBAR_W
        self.win_h = self.HEADER_H + self.PADDING * 2 + self.board_h

        self.board_x = self.PADDING
        self.board_y = self.HEADER_H + self.PADDING
        self.side_x = self.board_x + self.board_w + self.PADDING

        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption("Gesture-Controlled Snake | CV + One-Euro Filter")

        self.font_title = pygame.font.SysFont("consolas", 34, bold=True)
        self.font_h2 = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_body = pygame.font.SysFont("consolas", 14)
        self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_hud = pygame.font.SysFont("consolas", 18, bold=True)

        self._particles: list[Particle] = []
        self._shake_sec: float = 0.0
        self._shake_strength: float = 0.0
        self._pulse_time: float = 0.0
        self._banner_text: str = ""
        self._banner_until: float = 0.0
        self.difficulty_rects: dict[Difficulty, pygame.Rect] = self._build_difficulty_rects()
        self.start_rect: pygame.Rect | None = None

    def _build_difficulty_rects(self) -> dict[Difficulty, pygame.Rect]:
        cx = self.board_x + self.board_w // 2
        y = self.board_y + 72 + 46 + 48
        btn_w = 132
        gap = 14
        total_w = btn_w * 4 + gap * 3
        bx = cx - total_w // 2
        return {
            diff: pygame.Rect(bx + idx * (btn_w + gap), y, btn_w, 42)
            for idx, diff in enumerate(Difficulty)
        }

    def hit_test_difficulty(self, pos: tuple[int, int]) -> Difficulty | None:
        for diff, rect in self.difficulty_rects.items():
            if rect.collidepoint(pos):
                return diff
        return None

    def hit_test_start(self, pos: tuple[int, int]) -> bool:
        return self.start_rect is not None and self.start_rect.collidepoint(pos)

    def show_banner(self, text: str, duration_sec: float = 2.4) -> None:
        self._banner_text = text
        self._banner_until = self._pulse_time + duration_sec

    def spawn_burst(
        self,
        grid_pos: tuple[int, int],
        color: tuple[int, int, int],
        count: int = 16,
    ) -> None:
        cs = self.game_config.cell_size
        cx = grid_pos[0] * cs + cs * 0.5
        cy = grid_pos[1] * cs + cs * 0.5
        for _ in range(count):
            angle = random.uniform(0.0, math.tau)
            speed = random.uniform(60.0, 210.0)
            life = random.uniform(0.28, 0.55)
            self._particles.append(
                Particle(
                    x=cx,
                    y=cy,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed,
                    life=life,
                    max_life=life,
                    color=color,
                    radius=random.uniform(2.5, 5.2),
                )
            )

    def trigger_shake(self, strength: float = 7.0, duration_sec: float = 0.25) -> None:
        self._shake_strength = strength
        self._shake_sec = duration_sec

    def update_effects(self, dt: float) -> None:
        self._pulse_time += dt
        if self._shake_sec > 0:
            self._shake_sec = max(0.0, self._shake_sec - dt)

        alive: list[Particle] = []
        for p in self._particles:
            p.life -= dt
            if p.life > 0:
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.vx *= 0.94
                p.vy *= 0.94
                alive.append(p)
        self._particles = alive

    def render(
        self,
        *,
        engine: SnakeEngine,
        phase: GamePhase,
        alpha: float,
        best_score: int,
        game_fps: float,
        tracker: TrackerSnapshot,
        preview_rgb: Any,
        gesture_config: GestureConfig,
        gesture_mode: GestureMode,
        input_source: InputSource,
        show_pip: bool,
        show_debug: bool,
        sound_enabled: bool,
        recording: bool,
        calibration_progress: float,
        leaderboard: list[LeaderboardEntry],
        new_record: bool,
        last_export_msg: str,
        render_ms: float = 0.0,
    ) -> None:
        self.screen.fill(BG_APP)
        self._draw_header(engine, best_score, input_source, gesture_mode, recording, sound_enabled)

        shake_x, shake_y = 0, 0
        if self._shake_sec > 0:
            mag = self._shake_strength * (self._shake_sec / 0.25)
            shake_x = int(random.uniform(-mag, mag))
            shake_y = int(random.uniform(-mag, mag))

        self._draw_board(engine, alpha, shake_x, shake_y)
        self._draw_sidebar(
            engine=engine,
            tracker=tracker,
            preview_rgb=preview_rgb,
            gesture_config=gesture_config,
            gesture_mode=gesture_mode,
            game_fps=game_fps,
            show_pip=show_pip,
            show_debug=show_debug,
            render_ms=render_ms,
        )

        if phase == GamePhase.TITLE:
            self._draw_title_overlay(engine.difficulty, leaderboard, tracker)
        elif phase == GamePhase.PAUSED:
            self._draw_simple_overlay(
                "PAUSED",
                "Hold FIST or press SPACE to resume",
                "R Restart   K Calibrate   M Sound",
                ACCENT_CYAN,
            )
        elif phase == GamePhase.CALIBRATING:
            self._draw_calibration_overlay(calibration_progress, tracker.hand_detected)
        elif phase == GamePhase.GAME_OVER:
            self._draw_game_over_overlay(engine, best_score, new_record, leaderboard, last_export_msg)

        if self._banner_text and self._pulse_time < self._banner_until:
            self._draw_banner(self._banner_text)

        pygame.display.flip()

    def _draw_header(
        self,
        engine: SnakeEngine,
        best_score: int,
        input_source: InputSource,
        gesture_mode: GestureMode,
        recording: bool,
        sound_enabled: bool,
    ) -> None:
        pygame.draw.rect(self.screen, BG_PANEL, (0, 0, self.win_w, self.HEADER_H))
        pygame.draw.line(
            self.screen, BORDER_COLOR, (0, self.HEADER_H), (self.win_w, self.HEADER_H), 1
        )

        title = self.font_hud.render("GESTURE SNAKE", True, ACCENT_GREEN)
        self.screen.blit(title, (self.PADDING, 10))
        sub = self.font_small.render(
            f"{engine.spec.label.upper()}  |  {input_source.value} ({gesture_mode.value})",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub, (self.PADDING, 34))

        stats = [
            ("SCORE", f"{engine.score}", TEXT_PRIMARY),
            ("BEST", f"{max(best_score, engine.score)}", BONUS_GOLD),
            ("COMBO", f"x{max(1, engine.combo)}", ACCENT_CYAN),
            ("SPEED", f"{engine.current_tps:.1f} tps", TEXT_PRIMARY),
        ]
        x = self.PADDING + 260
        for label, val, color in stats:
            self.screen.blit(self.font_small.render(label, True, TEXT_MUTED), (x, 11))
            self.screen.blit(self.font_hud.render(val, True, color), (x, 28))
            x += 126

        # Right status pills
        pill_x = self.win_w - self.PADDING
        if recording:
            pill_x = self._draw_pill(pill_x, 18, "REC", FOOD_RED) - 8
        self._draw_pill(
            pill_x, 18, "SFX ON" if sound_enabled else "MUTED", ACCENT_GREEN if sound_enabled else TEXT_MUTED
        )

    def _draw_pill(self, right_x: int, y: int, label: str, color: tuple[int, int, int]) -> int:
        surf = self.font_small.render(label, True, color)
        w = surf.get_width() + 18
        rect = pygame.Rect(right_x - w, y, w, 24)
        pygame.draw.rect(self.screen, BG_BOARD, rect, border_radius=12)
        pygame.draw.rect(self.screen, color, rect, width=1, border_radius=12)
        self.screen.blit(surf, (rect.x + 9, rect.y + 5))
        return rect.x

    def _draw_board(self, engine: SnakeEngine, alpha: float, shake_x: int, shake_y: int) -> None:
        cs = self.game_config.cell_size
        bx = self.board_x + shake_x
        by = self.board_y + shake_y
        board_rect = pygame.Rect(bx, by, self.board_w, self.board_h)

        pygame.draw.rect(self.screen, BG_BOARD, board_rect, border_radius=8)
        for gx in range(1, self.game_config.grid_width):
            x = bx + gx * cs
            pygame.draw.line(self.screen, GRID_LINE, (x, by), (x, by + self.board_h))
        for gy in range(1, self.game_config.grid_height):
            y = by + gy * cs
            pygame.draw.line(self.screen, GRID_LINE, (bx, y), (bx + self.board_w, y))

        border_col = ACCENT_CYAN if engine.spec.wrap_walls else BORDER_COLOR
        pygame.draw.rect(self.screen, border_col, board_rect, width=2, border_radius=8)

        # Obstacles
        for ox, oy in engine.obstacles:
            rect = pygame.Rect(bx + ox * cs + 2, by + oy * cs + 2, cs - 4, cs - 4)
            pygame.draw.rect(self.screen, OBSTACLE_FILL, rect, border_radius=5)
            pygame.draw.rect(self.screen, OBSTACLE_EDGE, rect, width=1, border_radius=5)

        # Normal food with subtle pulse
        if engine.food is not None:
            fx = bx + engine.food[0] * cs + cs // 2
            fy = by + engine.food[1] * cs + cs // 2
            pulse = 1.0 + 0.12 * math.sin(self._pulse_time * 6.0)
            pygame.draw.circle(self.screen, FOOD_GLOW, (fx, fy), int(cs * 0.44 * pulse))
            pygame.draw.circle(self.screen, FOOD_RED, (fx, fy), int(cs * 0.30 * pulse))
            pygame.draw.circle(self.screen, (255, 210, 220), (fx - 3, fy - 3), 3)

        # Bonus golden food + countdown arc
        if engine.bonus_food is not None:
            gx = bx + engine.bonus_food[0] * cs + cs // 2
            gy = by + engine.bonus_food[1] * cs + cs // 2
            pulse = 1.0 + 0.16 * math.sin(self._pulse_time * 10.0)
            ring_rect = pygame.Rect(gx - cs // 2 + 1, gy - cs // 2 + 1, cs - 2, cs - 2)
            end_angle = math.pi / 2
            start_angle = end_angle - engine.bonus_ratio * math.tau
            pygame.draw.arc(self.screen, BONUS_GOLD, ring_rect, start_angle, end_angle, 3)
            pygame.draw.circle(self.screen, BONUS_GOLD, (gx, gy), int(cs * 0.31 * pulse))
            pygame.draw.circle(self.screen, (255, 251, 220), (gx - 3, gy - 3), 3)

        # Smooth interpolated snake segments
        n = len(engine.snake)
        clamped_alpha = max(0.0, min(1.0, alpha))
        for idx in range(n - 1, -1, -1):
            curr = engine.snake[idx]
            prev = engine.prev_snake[idx] if idx < len(engine.prev_snake) else curr
            dx = curr[0] - prev[0]
            dy = curr[1] - prev[1]
            # Avoid stretching across board during wall wrap-around
            if abs(dx) > 1 or abs(dy) > 1:
                px, py = float(curr[0]), float(curr[1])
            else:
                px = prev[0] + dx * clamped_alpha
                py = prev[1] + dy * clamped_alpha

            t = idx / max(1, n - 1)
            if idx == 0:
                color = ACCENT_GREEN
            else:
                color = (
                    int(SNAKE_BODY[0] * (1 - t) + SNAKE_TAIL[0] * t),
                    int(SNAKE_BODY[1] * (1 - t) + SNAKE_TAIL[1] * t),
                    int(SNAKE_BODY[2] * (1 - t) + SNAKE_TAIL[2] * t),
                )
            pad = 2 if idx == 0 else 3
            rect = pygame.Rect(
                int(bx + px * cs + pad),
                int(by + py * cs + pad),
                cs - pad * 2,
                cs - pad * 2,
            )
            pygame.draw.rect(self.screen, color, rect, border_radius=8 if idx == 0 else 6)

            if idx == 0:
                self._draw_eyes(rect, engine.direction)

        # Particles
        for p in self._particles:
            ratio = max(0.0, p.life / p.max_life)
            pygame.draw.circle(
                self.screen,
                p.color,
                (int(bx + p.x), int(by + p.y)),
                max(1, int(p.radius * ratio)),
            )

        # Subtle combo progress bar along bottom edge of board
        if engine.combo > 1 and engine.combo_ratio > 0:
            bar_w = int((self.board_w - 20) * engine.combo_ratio)
            pygame.draw.rect(
                self.screen,
                ACCENT_CYAN,
                (bx + 10, by + self.board_h - 6, bar_w, 3),
                border_radius=2,
            )

    def _draw_eyes(self, head_rect: pygame.Rect, direction: Direction) -> None:
        cx, cy = head_rect.center
        offset = 5
        spread = 5
        if direction == Direction.RIGHT:
            eyes = [(cx + offset, cy - spread), (cx + offset, cy + spread)]
        elif direction == Direction.LEFT:
            eyes = [(cx - offset, cy - spread), (cx - offset, cy + spread)]
        elif direction == Direction.UP:
            eyes = [(cx - spread, cy - offset), (cx + spread, cy - offset)]
        else:
            eyes = [(cx - spread, cy + offset), (cx + spread, cy + offset)]
        for ex, ey in eyes:
            pygame.draw.circle(self.screen, (10, 14, 22), (ex, ey), 3)
            pygame.draw.circle(self.screen, (255, 255, 255), (ex - 1, ey - 1), 1)

    def _draw_sidebar(
        self,
        *,
        engine: SnakeEngine,
        tracker: TrackerSnapshot,
        preview_rgb: Any,
        gesture_config: GestureConfig,
        gesture_mode: GestureMode,
        game_fps: float,
        show_pip: bool,
        show_debug: bool,
        render_ms: float = 0.0,
    ) -> None:
        panel_rect = pygame.Rect(self.side_x, self.board_y, self.SIDEBAR_W, self.board_h)
        pygame.draw.rect(self.screen, BG_PANEL, panel_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER_COLOR, panel_rect, width=1, border_radius=8)

        x = self.side_x + 16
        y = self.board_y + 14

        # Webcam PiP preview box
        pip_w, pip_h = self.SIDEBAR_W - 32, 206
        pip_rect = pygame.Rect(x, y, pip_w, pip_h)
        pygame.draw.rect(self.screen, BG_BOARD, pip_rect, border_radius=6)
        if show_pip and preview_rgb is not None:
            try:
                surf = pygame.image.frombuffer(
                    preview_rgb.tobytes(),
                    (preview_rgb.shape[1], preview_rgb.shape[0]),
                    "RGB",
                )
                surf = pygame.transform.smoothscale(surf, (pip_w, pip_h))
                self.screen.blit(surf, pip_rect.topleft)
            except Exception:
                self._draw_pip_placeholder(pip_rect, "Camera frame error")
        elif not show_pip:
            self._draw_pip_placeholder(pip_rect, "PiP hidden (press C)")
        else:
            self._draw_pip_placeholder(pip_rect, tracker.status_message)
        pygame.draw.rect(
            self.screen,
            ACCENT_GREEN if tracker.hand_detected else BORDER_COLOR,
            pip_rect,
            width=2,
            border_radius=6,
        )
        y += pip_h + 14

        # Virtual Joystick / Vector Compass
        compass_r = 56
        cx = self.side_x + self.SIDEBAR_W // 2
        cy = y + compass_r + 14
        label = self.font_small.render(
            f"VIRTUAL JOYSTICK  [{gesture_mode.value}]", True, TEXT_MUTED
        )
        self.screen.blit(label, (cx - label.get_width() // 2, y - 4))
        self._draw_compass(cx, cy, compass_r, tracker, gesture_config, gesture_mode)
        y = cy + compass_r + 18

        # Telemetry / Debug Readout
        pygame.draw.line(
            self.screen, BORDER_COLOR, (x, y), (self.side_x + self.SIDEBAR_W - 16, y), 1
        )
        y += 10
        if show_debug:
            rows = [
                ("Game/CV FPS", f"{game_fps:4.0f} / {tracker.cv_fps:4.0f}"),
                ("Inf p50/p95", f"{tracker.p50_ms:4.1f} / {tracker.p95_ms:4.1f}ms"),
                ("Render ms", f"{render_ms:5.2f} ms"),
                ("Tier/Reconn", f"{tracker.quality_tier} / {tracker.reconnect_attempts}"),
                ("Dropped", f"{tracker.dropped_frames}"),
                ("Pose / DZ", f"{tracker.gesture.pose_label} / {gesture_config.point_deadzone:.2f}"),
            ]
            for k, v in rows:
                self.screen.blit(self.font_small.render(k, True, TEXT_MUTED), (x, y))
                val_s = self.font_small.render(v, True, ACCENT_CYAN)
                self.screen.blit(val_s, (self.side_x + self.SIDEBAR_W - 16 - val_s.get_width(), y))
                y += 18
        else:
            status_s = self.font_small.render("Press T for live telemetry", True, TEXT_MUTED)
            self.screen.blit(status_s, (x, y))
            y += 26

        # Compact keybind legend pinned near bottom
        legend_y = self.board_y + self.board_h - 102
        pygame.draw.line(
            self.screen,
            BORDER_COLOR,
            (x, legend_y - 8),
            (self.side_x + self.SIDEBAR_W - 16, legend_y - 8),
            1,
        )
        lines = [
            "1-4 Difficulty   G Point/Swipe",
            "K   Calibrate    P A* Autopilot",
            "C   Toggle PiP   T Telemetry",
            "R   Record GIF   M Toggle SFX",
            "WASD / Arrows    Space Pause",
        ]
        for line in lines:
            self.screen.blit(self.font_small.render(line, True, TEXT_MUTED), (x, legend_y))
            legend_y += 17

    def _draw_pip_placeholder(self, rect: pygame.Rect, text: str) -> None:
        msg = self.font_small.render(text[:36], True, TEXT_MUTED)
        self.screen.blit(msg, (rect.centerx - msg.get_width() // 2, rect.centery - 8))

    def _draw_compass(
        self,
        cx: int,
        cy: int,
        radius: int,
        tracker: TrackerSnapshot,
        gesture_config: GestureConfig,
        gesture_mode: GestureMode,
    ) -> None:
        pygame.draw.circle(self.screen, BG_BOARD, (cx, cy), radius)
        pygame.draw.circle(self.screen, BORDER_COLOR, (cx, cy), radius, 1)
        pygame.draw.line(self.screen, GRID_LINE, (cx - radius, cy), (cx + radius, cy), 1)
        pygame.draw.line(self.screen, GRID_LINE, (cx, cy - radius), (cx, cy + radius), 1)

        if gesture_mode == GestureMode.POINT:
            dz_r = max(8, int(radius * min(0.85, gesture_config.point_deadzone / 1.1)))
            pygame.draw.circle(self.screen, WARN_AMBER, (cx, cy), dz_r, 1)

        vx, vy = tracker.gesture.vector
        scale = radius * 0.72 if gesture_mode == GestureMode.POINT else radius * 0.62
        px = int(cx + max(-1.1, min(1.1, vx)) * scale)
        py = int(cy + max(-1.1, min(1.1, vy)) * scale)
        dot_color = ACCENT_GREEN if tracker.gesture.direction is not None else TEXT_MUTED
        pygame.draw.line(self.screen, dot_color, (cx, cy), (px, py), 3)
        pygame.draw.circle(self.screen, dot_color, (px, py), 7)

        dir_label = tracker.gesture.direction.name if tracker.gesture.direction else "NEUTRAL"
        ds = self.font_small.render(dir_label, True, dot_color)
        self.screen.blit(ds, (cx - ds.get_width() // 2, cy + radius - 18))

    def _draw_dim_board(self, alpha: int = 195) -> None:
        overlay = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        overlay.fill((9, 13, 20, alpha))
        self.screen.blit(overlay, (self.board_x, self.board_y))

    def _draw_title_overlay(
        self,
        difficulty: Difficulty,
        leaderboard: list[LeaderboardEntry],
        tracker: TrackerSnapshot,
    ) -> None:
        self._draw_dim_board(205)
        cx = self.board_x + self.board_w // 2
        y = self.board_y + 72

        t = self.font_title.render("GESTURE SNAKE", True, ACCENT_GREEN)
        self.screen.blit(t, (cx - t.get_width() // 2, y))
        y += 46

        sub = self.font_body.render(
            "One-Euro Filtered Hand Tracking  •  Dual Gesture Modes  •  Telemetry",
            True,
            TEXT_MUTED,
        )
        self.screen.blit(sub, (cx - sub.get_width() // 2, y))
        y += 48

        # Difficulty buttons row (clickable + keyboard 1-4 / Left-Right arrows)
        self.difficulty_rects = self._build_difficulty_rects()
        mouse_pos = pygame.mouse.get_pos()
        for idx, diff in enumerate(Difficulty):
            spec = DIFFICULTY_SPECS[diff]
            active = diff == difficulty
            rect = self.difficulty_rects[diff]
            hovered = rect.collidepoint(mouse_pos)
            pygame.draw.rect(
                self.screen,
                ACCENT_GREEN if active else ((28, 38, 56) if hovered else BG_PANEL),
                rect,
                border_radius=6,
            )
            pygame.draw.rect(
                self.screen,
                ACCENT_CYAN if (hovered and not active) else BORDER_COLOR,
                rect,
                width=2 if hovered else 1,
                border_radius=6,
            )
            lbl = self.font_body.render(
                f"{idx + 1}. {spec.label}", True, BG_APP if active else TEXT_PRIMARY
            )
            self.screen.blit(lbl, (rect.centerx - lbl.get_width() // 2, rect.centery - 8))
        y = next(iter(self.difficulty_rects.values())).bottom + 12

        hint = self.font_small.render(
            "Click a mode, press 1–4, or use ← / → arrows", True, TEXT_MUTED
        )
        self.screen.blit(hint, (cx - hint.get_width() // 2, y))
        y += 26

        start_msg = self.font_h2.render(
            "Press ENTER, click here, or show OPEN PALM to start", True, TEXT_PRIMARY
        )
        self.start_rect = start_msg.get_rect(center=(cx, y + start_msg.get_height() // 2))
        if self.start_rect.collidepoint(mouse_pos):
            start_msg = self.font_h2.render(
                "Press ENTER, click here, or show OPEN PALM to start", True, ACCENT_GREEN
            )
        self.screen.blit(start_msg, self.start_rect.topleft)
        y += 32

        cam_msg = (
            "Webcam ready • Point index finger to steer, FIST pauses"
            if tracker.camera_available
            else tracker.status_message
        )
        cs = self.font_small.render(cam_msg, True, ACCENT_CYAN)
        self.screen.blit(cs, (cx - cs.get_width() // 2, y))
        y += 46

        self._draw_leaderboard_table(cx, y, f"TOP SCORES ({difficulty.value})", leaderboard)

    def _draw_calibration_overlay(self, progress: float, hand_detected: bool) -> None:
        self._draw_dim_board(215)
        cx = self.board_x + self.board_w // 2
        cy = self.board_y + self.board_h // 2

        title = self.font_title.render("CALIBRATING...", True, ACCENT_CYAN)
        self.screen.blit(title, (cx - title.get_width() // 2, cy - 86))

        msg = (
            "Hold your hand relaxed & neutral in view"
            if hand_detected
            else "Show your hand in the camera to begin sampling"
        )
        ms = self.font_body.render(msg, True, TEXT_PRIMARY)
        self.screen.blit(ms, (cx - ms.get_width() // 2, cy - 30))

        bar_w, bar_h = 340, 18
        rect = pygame.Rect(cx - bar_w // 2, cy + 16, bar_w, bar_h)
        pygame.draw.rect(self.screen, BG_PANEL, rect, border_radius=9)
        fill_w = int(bar_w * max(0.0, min(1.0, progress)))
        if fill_w > 0:
            pygame.draw.rect(self.screen, ACCENT_GREEN, (rect.x, rect.y, fill_w, bar_h), border_radius=9)
        pygame.draw.rect(self.screen, BORDER_COLOR, rect, width=1, border_radius=9)

        hint = self.font_small.render("Press ESC to cancel", True, TEXT_MUTED)
        self.screen.blit(hint, (cx - hint.get_width() // 2, cy + 54))

    def _draw_simple_overlay(
        self,
        title: str,
        line1: str,
        line2: str,
        color: tuple[int, int, int],
    ) -> None:
        self._draw_dim_board(190)
        cx = self.board_x + self.board_w // 2
        cy = self.board_y + self.board_h // 2

        t = self.font_title.render(title, True, color)
        self.screen.blit(t, (cx - t.get_width() // 2, cy - 52))
        s1 = self.font_body.render(line1, True, TEXT_PRIMARY)
        self.screen.blit(s1, (cx - s1.get_width() // 2, cy + 8))
        s2 = self.font_small.render(line2, True, TEXT_MUTED)
        self.screen.blit(s2, (cx - s2.get_width() // 2, cy + 38))

    def _draw_game_over_overlay(
        self,
        engine: SnakeEngine,
        best_score: int,
        new_record: bool,
        leaderboard: list[LeaderboardEntry],
        last_export_msg: str,
    ) -> None:
        self._draw_dim_board(215)
        cx = self.board_x + self.board_w // 2
        y = self.board_y + 66

        heading = "VICTORY!" if engine.victory else "GAME OVER"
        color = BONUS_GOLD if engine.victory else FOOD_RED
        t = self.font_title.render(heading, True, color)
        self.screen.blit(t, (cx - t.get_width() // 2, y))
        y += 46

        reason = f"Score: {engine.score}   Best: {max(best_score, engine.score)}   Cause: {engine.death_reason}"
        rs = self.font_h2.render(reason, True, TEXT_PRIMARY)
        self.screen.blit(rs, (cx - rs.get_width() // 2, y))
        y += 32

        if new_record:
            nr = self.font_body.render("★ NEW #1 HIGH SCORE! ★", True, BONUS_GOLD)
            self.screen.blit(nr, (cx - nr.get_width() // 2, y))
        y += 30

        prompt = self.font_body.render(
            "ENTER / OPEN PALM: Play Again   •   E: Export Replay GIF   •   ESC: Menu",
            True,
            ACCENT_CYAN,
        )
        self.screen.blit(prompt, (cx - prompt.get_width() // 2, y))
        y += 28

        if last_export_msg:
            em = self.font_small.render(last_export_msg, True, ACCENT_GREEN)
            self.screen.blit(em, (cx - em.get_width() // 2, y))
        y += 36

        self._draw_leaderboard_table(cx, y, f"LEADERBOARD ({engine.difficulty.value})", leaderboard)

    def _draw_leaderboard_table(
        self,
        cx: int,
        y: int,
        heading: str,
        entries: list[LeaderboardEntry],
    ) -> None:
        hs = self.font_body.render(heading, True, BONUS_GOLD)
        self.screen.blit(hs, (cx - hs.get_width() // 2, y))
        y += 26
        if not entries:
            empty = self.font_small.render("No scores yet — set the first record!", True, TEXT_MUTED)
            self.screen.blit(empty, (cx - empty.get_width() // 2, y))
            return
        for rank, e in enumerate(entries[:5], start=1):
            row = f"#{rank}  {e.score:>5} pts   x{max(1, e.max_combo):<2}  {e.input_mode[:4]}/{e.gesture_mode}"
            rs = self.font_body.render(row, True, TEXT_PRIMARY if rank == 1 else TEXT_MUTED)
            self.screen.blit(rs, (cx - rs.get_width() // 2, y))
            y += 22

    def _draw_banner(self, text: str) -> None:
        surf = self.font_body.render(text, True, BG_APP)
        w = surf.get_width() + 28
        rect = pygame.Rect(self.board_x + self.board_w // 2 - w // 2, self.board_y + 12, w, 30)
        pygame.draw.rect(self.screen, ACCENT_GREEN, rect, border_radius=15)
        self.screen.blit(surf, (rect.x + 14, rect.y + 6))
