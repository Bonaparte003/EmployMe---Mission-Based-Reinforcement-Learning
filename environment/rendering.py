from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from environment.custom_env import EmployMeEnv

BG = (232, 236, 242)
CARD = (255, 255, 255)
WHITE = (255, 255, 255)
INSET = (244, 247, 251)
TEXT = (28, 34, 42)
MUTED = (120, 132, 148)
SOFT = (180, 190, 204)
ACCENT = (46, 168, 120)
WARN = (232, 140, 64)
DANGER = (220, 84, 84)
BLUE = (72, 148, 220)
VIOLET = (132, 112, 210)
TEAL = (48, 168, 168)
ORANGE = (236, 140, 56)
GREEN = (56, 176, 120)
PINK = (220, 96, 128)

ZONE_ACCENTS = {
    "waiting": GREEN,
    "training": ORANGE,
    "coaching": VIOLET,
    "interview": BLUE,
    "entrepreneurship": TEAL,
    "marketplace": (96, 164, 88),
    "employment": GREEN,
    "dropout": DANGER,
}

AVATAR_SHIRTS = [
    GREEN,
    ORANGE,
    VIOLET,
    BLUE,
    TEAL,
]


def _blend(
    a: tuple[int, int, int],
    b: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    t = float(np.clip(t, 0.0, 1.0))
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


class EmployMeRenderer:
    """Light skeuomorphic layout: floating cards, avatars, decision panel."""

    WIDTH = 1400
    HEIGHT = 880

    def __init__(self, env: EmployMeEnv) -> None:
        self.env = env
        self.screen = None
        self.clock = None
        self.font = None
        self.small_font = None
        self.tiny_font = None
        self.title_font = None
        self.brand_font = None
        self._pygame = None
        self._zone_rects: dict[str, tuple[int, int, int, int]] = {}
        self._init_pygame()

    def _init_pygame(self) -> None:
        import pygame

        self._pygame = pygame
        pygame.init()
        flags = 0
        if self.env.render_mode == "rgb_array":
            flags = pygame.HIDDEN
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT), flags)
        pygame.display.set_caption("EmployMe · Decision Simulation")
        self.clock = pygame.time.Clock()
        self.brand_font = pygame.font.SysFont("Avenir Next", 28, bold=True)
        self.title_font = pygame.font.SysFont("Avenir Next", 22, bold=True)
        self.font = pygame.font.SysFont("Avenir Next", 16)
        self.small_font = pygame.font.SysFont("Avenir Next", 13)
        self.tiny_font = pygame.font.SysFont("Avenir Next", 11)

    def render(self, mode: str = "human") -> np.ndarray | None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None

        self.screen.fill(BG)
        self._draw_header()
        self._draw_zones()
        self._draw_candidates()
        self._draw_decision_panel()
        self._draw_footer()

        if mode == "human":
            pygame.display.flip()
            if self.clock is not None:
                self.clock.tick(self.env.metadata["render_fps"])
            return None

        frame = pygame.surfarray.array3d(self.screen)
        return np.transpose(frame, (1, 0, 2))


    def _shadow(
        self,
        rect: tuple[int, int, int, int],
        radius: int = 22,
        depth: int = 5,
    ) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        x, y, w, h = rect
        pad = depth * 3
        surf = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)
        for i in range(depth, 0, -1):
            alpha = int(10 + (depth - i) * 6)
            pygame.draw.rect(
                surf,
                (40, 50, 70, alpha),
                (pad - i, pad - i + 2, w + i * 2, h + i * 2),
                border_radius=radius + i,
            )
        self.screen.blit(surf, (x - pad, y - pad))

    def _card(
        self,
        rect: tuple[int, int, int, int],
        radius: int = 22,
        border: tuple[int, int, int] | None = None,
        border_width: int = 2,
        fill: tuple[int, int, int] = CARD,
    ) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        self._shadow(rect, radius=radius)
        pygame.draw.rect(self.screen, fill, rect, border_radius=radius)
        x, y, w, h = rect
        sheen = pygame.Surface((w, h), pygame.SRCALPHA)
        for row in range(min(40, h)):
            alpha = int(28 * (1 - row / 40))
            pygame.draw.line(sheen, (255, 255, 255, alpha), (8, row), (w - 8, row))
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, w, h), border_radius=radius)
        sheen.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self.screen.blit(sheen, (x, y))
        if border is not None:
            pygame.draw.rect(
                self.screen, border, rect, width=border_width, border_radius=radius
            )

    def _pill(
        self,
        rect: tuple[int, int, int, int],
        fill: tuple[int, int, int],
        border: tuple[int, int, int] | None = None,
    ) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        radius = rect[3] // 2
        self._shadow(rect, radius=radius, depth=3)
        pygame.draw.rect(self.screen, fill, rect, border_radius=radius)
        if border is not None:
            pygame.draw.rect(self.screen, border, rect, width=1, border_radius=radius)

    def _bar(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        value: float,
        color: tuple[int, int, int],
    ) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        pygame.draw.rect(self.screen, INSET, (x, y, w, h), border_radius=h // 2)
        fill = max(0, int(w * float(np.clip(value, 0.0, 1.0))))
        if fill > 0:
            for col in range(fill):
                tone = _blend(color, WHITE, 0.15 * (1 - col / max(fill, 1)))
                pygame.draw.line(self.screen, tone, (x + col, y), (x + col, y + h - 1))
            pygame.draw.rect(
                self.screen, color, (x, y, fill, h), width=1, border_radius=h // 2
            )

    def _wrap(self, text: str, max_chars: int = 42) -> list[str]:
        words = text.split()
        lines: list[str] = []
        current = ""
        for word in words:
            trial = f"{current} {word}".strip()
            if len(trial) <= max_chars:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines or [""]


    def _icon_badge(
        self,
        x: int,
        y: int,
        color: tuple[int, int, int],
        kind: str,
    ) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        size = 28
        soft = pygame.Surface((size + 8, size + 8), pygame.SRCALPHA)
        pygame.draw.rect(
            soft, (*color, 36), (0, 0, size + 8, size + 8), border_radius=10
        )
        self.screen.blit(soft, (x - 4, y - 4))
        pygame.draw.rect(self.screen, color, (x, y, size, size), border_radius=8)
        # lighter inner face
        pygame.draw.rect(
            self.screen,
            _blend(color, WHITE, 0.25),
            (x + 2, y + 2, size - 4, size // 2),
            border_radius=6,
        )
        cx, cy = x + size // 2, y + size // 2
        ink = WHITE
        if kind == "people":
            pygame.draw.circle(self.screen, ink, (cx - 4, cy - 3), 3)
            pygame.draw.circle(self.screen, ink, (cx + 5, cy - 2), 2)
            pygame.draw.ellipse(self.screen, ink, (cx - 9, cy + 2, 10, 7))
            pygame.draw.ellipse(self.screen, ink, (cx + 1, cy + 3, 8, 6))
        elif kind == "grad":
            pygame.draw.polygon(
                self.screen,
                ink,
                [(cx, cy - 6), (cx - 8, cy - 1), (cx + 8, cy - 1)],
            )
            pygame.draw.rect(self.screen, ink, (cx - 5, cy, 10, 5))
        elif kind == "chat":
            pygame.draw.ellipse(self.screen, ink, (cx - 7, cy - 5, 14, 10))
            pygame.draw.polygon(
                self.screen, ink, [(cx - 2, cy + 4), (cx - 6, cy + 8), (cx + 2, cy + 4)]
            )
        elif kind == "exit":
            pygame.draw.rect(self.screen, ink, (cx - 5, cy - 6, 8, 12), width=2)
            pygame.draw.line(self.screen, ink, (cx + 2, cy), (cx + 8, cy), 2)
            pygame.draw.line(self.screen, ink, (cx + 5, cy - 3), (cx + 8, cy), 2)
            pygame.draw.line(self.screen, ink, (cx + 5, cy + 3), (cx + 8, cy), 2)
        elif kind == "briefcase":
            pygame.draw.rect(self.screen, ink, (cx - 7, cy - 3, 14, 10), border_radius=2)
            pygame.draw.rect(self.screen, ink, (cx - 3, cy - 6, 6, 4), width=1)
        elif kind == "rocket":
            pygame.draw.ellipse(self.screen, ink, (cx - 3, cy - 8, 6, 14))
            pygame.draw.polygon(
                self.screen, ink, [(cx - 3, cy + 4), (cx - 7, cy + 8), (cx - 1, cy + 6)]
            )
            pygame.draw.polygon(
                self.screen, ink, [(cx + 3, cy + 4), (cx + 7, cy + 8), (cx + 1, cy + 6)]
            )
        elif kind == "cart":
            pygame.draw.rect(self.screen, ink, (cx - 6, cy - 4, 12, 8), width=2)
            pygame.draw.circle(self.screen, ink, (cx - 3, cy + 7), 2)
            pygame.draw.circle(self.screen, ink, (cx + 4, cy + 7), 2)
        elif kind == "check":
            pygame.draw.circle(self.screen, ink, (cx, cy), 7, width=2)
            pygame.draw.lines(
                self.screen, ink, False, [(cx - 4, cy), (cx - 1, cy + 3), (cx + 5, cy - 3)], 2
            )


    def _draw_avatar(
        self,
        x: int,
        y: int,
        candidate_id: int,
        selected: bool = False,
        status: str = "active",
    ) -> None:
        """Back-of-head skeuomorphic avatar with numbered shirt + chair."""
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        shirt = AVATAR_SHIRTS[candidate_id % len(AVATAR_SHIRTS)]
        if status == "dropout":
            shirt = _blend(DANGER, MUTED, 0.35)
        elif status == "employed":
            shirt = GREEN
        elif status == "business":
            shirt = TEAL

        shadow = pygame.Surface((48, 16), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (40, 50, 70, 40), (0, 0, 48, 16))
        self.screen.blit(shadow, (x - 24, y + 26))

        if selected:
            ring = pygame.Surface((64, 64), pygame.SRCALPHA)
            pygame.draw.circle(ring, (*ORANGE, 60), (32, 32), 30)
            self.screen.blit(ring, (x - 32, y - 24))

        chair_back = (214, 220, 230)
        chair_seat = (198, 206, 218)
        pygame.draw.rect(self.screen, chair_back, (x - 16, y + 4, 32, 14), border_radius=5)
        pygame.draw.rect(
            self.screen, _blend(chair_back, MUTED, 0.25), (x - 16, y + 4, 32, 14), width=1, border_radius=5
        )
        pygame.draw.ellipse(self.screen, chair_seat, (x - 18, y + 14, 36, 12))

        pygame.draw.ellipse(self.screen, shirt, (x - 14, y + 0, 28, 24))
        pygame.draw.ellipse(
            self.screen, _blend(shirt, WHITE, 0.28), (x - 11, y + 0, 22, 11)
        )
        pygame.draw.ellipse(
            self.screen, _blend(shirt, (0, 0, 0), 0.12), (x - 12, y + 12, 24, 10)
        )
        num = self.tiny_font.render(str(candidate_id + 1), True, WHITE)
        self.screen.blit(num, (x - num.get_width() // 2, y + 8))

        hair = (48, 40, 52) if status != "dropout" else (100, 88, 96)
        pygame.draw.circle(self.screen, hair, (x, y - 6), 13)
        pygame.draw.ellipse(
            self.screen, _blend(hair, WHITE, 0.22), (x - 7, y - 16, 10, 8)
        )
        # ears
        skin = (220, 178, 148)
        pygame.draw.circle(self.screen, skin, (x - 12, y - 4), 3)
        pygame.draw.circle(self.screen, skin, (x + 12, y - 4), 3)
        # neck
        pygame.draw.rect(self.screen, skin, (x - 4, y + 4, 8, 5), border_radius=2)

        if status == "active":
            candidate = self.env.candidates[candidate_id]
            self._bar(x - 16, y + 30, 32, 3, candidate["technical_skill"], ACCENT)
            self._bar(x - 16, y + 35, 32, 3, candidate["motivation"], WARN)


    def _draw_header(self) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        brand = self.brand_font.render("EmployMe", True, TEXT)
        self.screen.blit(brand, (28, 22))
        sep = self.font.render("·", True, SOFT)
        self.screen.blit(sep, (28 + brand.get_width() + 10, 28))
        self.screen.blit(sub, (28 + brand.get_width() + 24, 28))

        info = self.env._get_info()
        label = f"Week {int(info['week'])} / {self.env.max_weeks}"
        text = self.small_font.render(label, True, TEXT)
        pill_w = text.get_width() + 28
        pill = (self.WIDTH - pill_w - 36, 18, pill_w, 36)
        self._pill(pill, CARD)
        self.screen.blit(text, (pill[0] + 14, pill[1] + 10))

    def _active_zone_key(self) -> str | None:
        mapping = {
            0: "waiting",
            1: "training",
            2: "coaching",
            3: "interview",
            4: "employment",
            5: "entrepreneurship",
            6: "marketplace",
            7: "waiting",
        }
        if self.env.last_intervention_id < 0:
            return None
        return mapping.get(self.env.last_intervention_id)

    def _draw_zones(self) -> None:
        zones = [
            ("Waiting Area", "waiting", "people", 24, 72, 260, 250),
            ("Dropout Exit", "dropout", "exit", 24, 340, 260, 220),
            ("Training Centre", "training", "grad", 304, 72, 210, 150),
            ("Career Coaching", "coaching", "chat", 530, 72, 210, 150),
            ("Job Interview Prep", "interview", "briefcase", 304, 240, 210, 150),
            ("Entrepreneurship Hub", "entrepreneurship", "rocket", 530, 240, 210, 150),
            ("Marketplace", "marketplace", "cart", 304, 408, 210, 152),
            ("Employment Area", "employment", "check", 530, 408, 210, 152),
        ]
        active = self._active_zone_key()
        self._zone_rects = {}
        for name, key, icon, x, y, w, h in zones:
            rect = (x, y, w, h)
            self._zone_rects[key] = rect
            accent = ZONE_ACCENTS[key]
            border = accent if key == active else None
            self._card(rect, radius=24, border=border, border_width=3)
            self._icon_badge(x + 16, y + 16, accent, icon)
            title = self.font.render(name, True, TEXT)
            self.screen.blit(title, (x + 54, y + 20))

    def _candidate_status(self, candidate: dict[str, float]) -> str:
        if candidate["dropout_status"] == 1.0:
            return "dropout"
        if candidate["employment_status"] == 1.0:
            return "employed"
        if candidate["business_status"] == 1.0:
            return "business"
        return "active"

    def _candidate_zone_key(self, idx: int, candidate: dict[str, float]) -> str:
        status = self._candidate_status(candidate)
        if status == "dropout":
            return "dropout"
        if status == "employed":
            return "employment"
        if status == "business":
            if self.env.last_candidate_id == idx and self.env.last_intervention_id == 6:
                return "marketplace"
            return "entrepreneurship"
        if (
            self.env.last_candidate_id == idx
            and self.env.last_intervention_id >= 0
        ):
            mapping = {
                0: "waiting",
                1: "training",
                2: "coaching",
                3: "interview",
                4: "employment",
                5: "entrepreneurship",
                6: "marketplace",
                7: "waiting",
            }
            return mapping.get(self.env.last_intervention_id, "waiting")
        return "waiting"

    def _draw_candidates(self) -> None:
        buckets: dict[str, list[int]] = {key: [] for key in self._zone_rects}
        for idx, candidate in enumerate(self.env.candidates):
            key = self._candidate_zone_key(idx, candidate)
            buckets.setdefault(key, []).append(idx)

        for key, indices in buckets.items():
            if key not in self._zone_rects or not indices:
                continue
            x, y, w, h = self._zone_rects[key]
            cols = 3 if w > 240 else 2
            origin_x = x + 36
            origin_y = y + 70
            gap_x = 70 if cols == 3 else 90
            gap_y = 70
            for i, idx in enumerate(indices):
                cx = origin_x + (i % cols) * gap_x
                cy = origin_y + (i // cols) * gap_y
                if cy > y + h - 40:
                    break
                self._draw_avatar(
                    cx,
                    cy,
                    idx,
                    selected=idx == self.env.last_candidate_id,
                    status=self._candidate_status(self.env.candidates[idx]),
                )

    def _draw_decision_panel(self) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        panel = (770, 72, 606, 548)
        self._card(panel, radius=26)
        px, py, pw, ph = panel

        heading = self.title_font.render("This week's decision", True, TEXT)
        self.screen.blit(heading, (px + 28, py + 18))

        decision = getattr(self.env, "last_decision", {}) or {}
        who = str(
            decision.get("who")
            or (
                f"Candidate {self.env.last_candidate_id + 1}"
                if self.env.last_candidate_id >= 0
                else "—"
            )
        )
        what = str(
            decision.get("what")
            or (
                self.env.last_action_text.split(": ", 1)[-1].replace("_", " ")
                if self.env.last_action_text
                else "awaiting first action"
            )
        )
        why = str(decision.get("why") or "Agent selects who to help and how")
        signals = str(decision.get("signals") or "")

        y = py + 54
        rows = [
            ("WHO", who, GREEN),
            ("WHAT", what, ORANGE),
            ("WHY", why, TEXT),
        ]
        if signals:
            rows.append(("SIGNALS", signals, MUTED))

        for label, value, colour in rows:
            tag = self.tiny_font.render(label, True, MUTED)
            self.screen.blit(tag, (px + 28, y))
            text_y = y + 14
            for line in self._wrap(str(value), 50)[:2]:
                surf = self.font.render(line, True, colour)
                self.screen.blit(surf, (px + 28, text_y))
                text_y += 18
            y = text_y + 6

        alternatives = decision.get("alternatives") or []
        if alternatives:
            tag = self.tiny_font.render("NEAR ALTERNATIVES", True, MUTED)
            self.screen.blit(tag, (px + 28, y))
            y += 16
            for alt_label, score in alternatives[:3]:
                line = self.small_font.render(
                    f"·  {alt_label}   {score:.3f}", True, MUTED
                )
                self.screen.blit(line, (px + 28, y))
                y += 16
            y += 6

        # Focus profile — always reserve room for 5 bars + KPI chips
        chip_y = py + ph - 70
        profile_top = min(y + 4, chip_y - 160)
        focus_id = (
            self.env.last_candidate_id if self.env.last_candidate_id >= 0 else 0
        )
        candidate = self.env.candidates[focus_id]
        focus = self.font.render(
            f"Focus profile  ·  Candidate {focus_id + 1}", True, TEXT
        )
        self.screen.blit(focus, (px + 28, profile_top))
        bar_y = profile_top + 26

        metrics = [
            ("Skill", candidate["technical_skill"], GREEN),
            ("Soft skill", candidate["soft_skill"], BLUE),
            ("Motivation", candidate["motivation"], ORANGE),
            ("Readiness", candidate["interview_readiness"], VIOLET),
            ("Dropout risk", candidate["dropout_risk"], DANGER),
        ]
        for label, value, color in metrics:
            text = self.small_font.render(f"{label}  {value * 100:.0f}%", True, MUTED)
            self.screen.blit(text, (px + 28, bar_y))
            self._bar(px + 150, bar_y + 4, pw - 200, 11, value, color)
            bar_y += 24

        info = self.env._get_info()
        pygame.draw.line(
            self.screen, (226, 230, 238), (px + 24, chip_y - 12), (px + pw - 24, chip_y - 12), 1
        )
        chip_x = px + 24
        for label, value, colour in (
            ("Budget", f"{info['budget']:.1f}", GREEN),
            ("Employed", f"{int(info['employed'])}", TEXT),
            ("Businesses", f"{int(info['businesses'])}", TEXT),
            ("Dropouts", f"{int(info['dropouts'])}", DANGER if info["dropouts"] else TEXT),
        ):
            chip_x += self._kpi_chip(chip_x, chip_y, label, value, colour) + 12

    def _kpi_chip(
        self,
        x: int,
        y: int,
        label: str,
        value: str,
        accent: tuple[int, int, int],
    ) -> int:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        label_surf = self.tiny_font.render(label, True, MUTED)
        value_surf = self.font.render(value, True, accent)
        width = max(label_surf.get_width(), value_surf.get_width()) + 28
        rect = (x, y, width, 50)
        self._shadow(rect, radius=14, depth=3)
        pygame.draw.rect(self.screen, CARD, rect, border_radius=14)
        pygame.draw.rect(self.screen, (230, 234, 240), rect, width=1, border_radius=14)
        self.screen.blit(label_surf, (x + 12, y + 8))
        self.screen.blit(value_surf, (x + 12, y + 24))
        return width

    def _sparkline(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        values: np.ndarray,
    ) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        if len(values) < 2:
            return
        vals = np.clip(values.astype(float), 0.0, 1.0)
        points = []
        for i, v in enumerate(vals):
            px = x + int(i * (w - 1) / (len(vals) - 1))
            py = y + h - int(v * (h - 2)) - 1
            points.append((px, py))
        if len(points) >= 2:
            pygame.draw.lines(self.screen, BLUE, False, points, 2)
            for px, py in points:
                pygame.draw.circle(self.screen, BLUE, (px, py), 3)
                pygame.draw.circle(self.screen, WHITE, (px, py), 1)

    def _draw_footer(self) -> None:
        pygame = self._pygame
        assert pygame is not None and self.screen is not None
        footer = (24, 740, self.WIDTH - 48, 96)
        self._card(footer, radius=26)
        fx, fy, fw, _fh = footer

        action = (self.env.last_action_text or "Awaiting first action").replace("_", " ")
        reward = self.env.last_reward
        reward_color = GREEN if reward >= 0 else DANGER

        tag = self.tiny_font.render("ACTION", True, MUTED)
        self.screen.blit(tag, (fx + 28, fy + 14))
        self.screen.blit(self.font.render(action, True, TEXT), (fx + 28, fy + 32))

        tag = self.tiny_font.render("REWARD", True, MUTED)
        self.screen.blit(tag, (fx + 28, fy + 60))
        self.screen.blit(
            self.title_font.render(f"{reward:+.2f}", True, reward_color),
            (fx + 100, fy + 54),
        )

        mid_x = fx + 380
        slots = self.small_font.render(
            (
                f"Training slots  {self.env.training_slots}"
                f"     ·     Coaching slots  {self.env.coaching_slots}"
            ),
            True,
            MUTED,
        )
        self.screen.blit(slots, (mid_x, fy + 18))

        demand_tag = self.tiny_font.render("MARKET DEMAND", True, MUTED)
        self.screen.blit(demand_tag, (mid_x, fy + 48))
        self._sparkline(mid_x, fy + 64, 160, 22, self.env.market_demand)
        market = "   ".join(f"{d:.2f}" for d in self.env.market_demand)
        self.screen.blit(
            self.small_font.render(market, True, MUTED),
            (mid_x + 180, fy + 66),
        )

        # Intentionally no "Next Decision" control — play.py advances on its own.

    def close(self) -> None:
        if self._pygame is not None:
            self._pygame.display.quit()
            self._pygame.quit()
            self._pygame = None
            self.screen = None
