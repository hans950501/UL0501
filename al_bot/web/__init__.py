"""輕量本機 Web 控制台（純標準庫 ThreadingHTTPServer，極低記憶體佔用）."""

from al_bot.web.server import start_web_server

__all__ = ["start_web_server"]
