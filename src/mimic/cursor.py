"""A visible mouse cursor that moves to each element before the agent acts.

Playwright acts without a pointer, which is fast but hard to follow. With the cursor on
(`mimic run --cursor`, `MIMIC_CURSOR=true` in .env, or "Show cursor" in the dashboard), every
step glides the pointer to its element, ripples on clicks and types text a few letters at a
time, so a person watching the dashboard (or a recording) sees what the agent does.

It is only an overlay drawn inside the page: it never takes the clicks (pointer-events: none),
and any problem with it is ignored, so it cannot make a step fail. It makes runs slower, so
benchmarks and A/B tests leave it off.
"""

from __future__ import annotations

import math

TEXT_TYPES = {"", "text", "email", "search", "tel", "url", "textarea"}

CURSOR_JS = r"""
(() => {
  if (window.__mimicCursor) return;
  const store = {
    get() {
      try { return JSON.parse(sessionStorage.getItem('__mimic_pos') || 'null'); }
      catch (e) { return null; }
    },
    set(p) { try { sessionStorage.setItem('__mimic_pos', JSON.stringify(p)); } catch (e) {} },
  };
  const make = () => {
    if (!document.documentElement) return;
    const c = document.createElement('div');
    c.id = '__mimic_cursor';
    c.style.cssText = 'position:fixed;left:0;top:0;width:36px;height:36px;z-index:2147483647;' +
      'pointer-events:none;will-change:transform;filter:drop-shadow(0 2px 3px rgba(0,0,0,.35));';
    c.innerHTML = '<svg width="36" height="36" viewBox="0 0 30 30">' +
      '<path d="M4 3 L4 24 L9.5 18.8 L13.6 27.5 L17.4 25.9 L13.4 17.3 L21 17.3 Z" ' +
      'fill="#fff" stroke="#0f172a" stroke-width="1.7" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(c);
    let pos = store.get() || { x: innerWidth * 0.5, y: innerHeight * 0.8 };
    const place = (x, y, ms) => {
      c.style.transition = 'transform ' + ms + 'ms cubic-bezier(.25,.75,.25,1)';
      c.style.transform = 'translate(' + (x - 4) + 'px,' + (y - 3) + 'px)';
      pos = { x: x, y: y };
      store.set(pos);
    };
    place(pos.x, pos.y, 0);
    window.__mimicCursor = {
      move: (x, y, ms) => place(x, y, ms),
      pos: () => pos,
      click: () => {
        const r = document.createElement('div');
        r.style.cssText = 'position:fixed;left:' + (pos.x - 14) + 'px;' +
          'top:' + (pos.y - 14) + 'px;' +
          'width:28px;height:28px;border-radius:50%;border:3px solid #38bdf8;z-index:2147483646;' +
          'pointer-events:none;opacity:.95;' +
          'transition:transform 450ms ease-out,opacity 450ms ease-out;';
        document.documentElement.appendChild(r);
        requestAnimationFrame(() => { r.style.transform = 'scale(2.2)'; r.style.opacity = '0'; });
        setTimeout(() => r.remove(), 520);
      },
    };
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', make, { once: true });
  } else {
    make();
  }
})();
"""


class Cursor:
    """Draws and moves the pointer on one Playwright page (and the pages it navigates to)."""

    def __init__(self, page, speed: float = 1.0):
        self.page = page
        self.speed = max(speed, 0.1)
        try:
            page.add_init_script(CURSOR_JS)  # every page loaded from now on
        except Exception:  # noqa: BLE001
            pass
        self._ensure()

    def _ensure(self) -> None:
        try:
            self.page.evaluate(CURSOR_JS)  # the page already open
        except Exception:  # noqa: BLE001
            pass

    def _wait(self, ms: float) -> None:
        self.page.wait_for_timeout(int(ms / self.speed))

    def point_at(self, locator) -> None:
        """Glide to the element: its center, or near the start of a wide field."""
        try:
            locator.scroll_into_view_if_needed(timeout=500)
            box = locator.bounding_box(timeout=500)
            if not box:
                return
            self._ensure()
            x = box["x"] + (min(36, box["width"] / 2) if box["width"] > 160 else box["width"] / 2)
            y = box["y"] + box["height"] / 2
            px, py = self.page.evaluate(
                "() => { const p = window.__mimicCursor && window.__mimicCursor.pos();"
                " return p ? [p.x, p.y] : [0, 0]; }"
            )
            ms = min(650, max(220, math.hypot(x - px, y - py) * 0.8)) / self.speed
            self.page.evaluate(
                "([x, y, ms]) => window.__mimicCursor && window.__mimicCursor.move(x, y, ms)",
                [x, y, int(ms)],
            )
            self.page.wait_for_timeout(int(ms) + 60)
        except Exception:  # noqa: BLE001 - the overlay must never break a step
            pass

    def click(self) -> None:
        try:
            self.page.evaluate("() => window.__mimicCursor && window.__mimicCursor.click()")
            self._wait(140)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def types_visibly(element_type: str | None, value: str) -> bool:
        return (element_type or "") in TEXT_TYPES and 0 < len(value) <= 80

    def type_into(self, locator, value: str, timeout: int) -> None:
        """Fill a text field a few letters at a time; the last fill is the exact value."""
        step = max(1, len(value) // 12)
        for k in range(step, len(value), step):
            locator.fill(value[:k], timeout=timeout)
            self._wait(28)
        locator.fill(value, timeout=timeout)
