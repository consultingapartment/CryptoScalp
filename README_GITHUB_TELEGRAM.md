# Trading_Research_v3.2.4 — GitHub Actions + Telegram Удирдамж

## 1. GitHub Repository тохируулах (3 алхам)
1. `Trading_Research_v3.2.4.zip`-ийг задалж, доторх бүх файлыг (`.github/workflows/` хавтсыг оруулан) өөрийн **Private** GitHub репозиторий руу push хийнэ.
2. **GitHub -> Settings -> Actions -> General -> Workflow permissions** хэсэгт:
   - **Read and write permissions** сонгоод **Save** дарна (workflow-ууд `data/` хавтас руу CSV/SQLite хадгалахад шаардлагатай).
3. **GitHub -> Settings -> Secrets and variables -> Actions -> New repository secret** хэсэгт доорх нууц утгуудыг нэмнэ:
   - `TELEGRAM_BOT_TOKEN` — `@BotFather`-аас авсан bot token (заавал).
   - `TELEGRAM_CHAT_ID` — таны хувийн chat ID эсвэл Telegram group ID (заавал).
   - `TELEGRAM_THREAD_ID` — Telegram group topic ID (заавал биш).
   - `BINANCE_PROXY_URL` — хэрэв GitHub-ийн АНУ-ын runner дээр Binance `HTTP 451 GEO_BLOCKED` алдаа заавал АНУ-аас гаднах (Сингапур/Токио/Европ) HTTP/HTTPS proxy хаяг оруулна (жишээ: `http://user:pass@host:port`).
   - `BINANCE_BASE_URL` — өөрийн reverse proxy ашиглавал (заавал биш, үндсэн нь `https://fapi.binance.com`).

## 2. Эхний шалгалт (1 товчоор)
1. GitHub дээр **Actions -> `01 - Unit Tests & Live Binance Smoke Check` -> Run workflow** дарна.
2. Энэ workflow нь:
   - Бүх оффлайн unit & contract тестийг ажиллуулна.
   - Бодит Binance API-тай холбогдож (`live_smoke_check.py`) `HTTP 451` эсвэл амжилттай эсэхийг шалгана.
   - Үр дүнг **Telegram** руу шууд илгээж, `live-smoke-log` artifact болгон хадгална.

## 3. Автомат хуваарь (UTC -> Улаанбаатар UTC+8)
| Workflow | Cron (UTC) | Улаанбаатар (UTC+8) | Гүйцэтгэх ажил + Telegram |
| :--- | :--- | :--- | :--- |
| `02_scan_0600.yml` | `0 22 * * *` | `06:00` | Топ 10 + 3 Primary кандидат шүүх -> `data/snapshots/` commit -> Telegram |
| `03_signal_cycle.yml` | `*/5 23 * * *`, `*/5 0,1 * * *` | `07:00–09:55` | 5м тутам дохио шалгах (`08:00` fade нь 15м хүртэл cron хоцрогдолд тэсвэртэй) -> SQLite+CSV commit -> Telegram |
| `04_collect_1005.yml` | `5 2 * * *` | `10:05` | 5m+1m+Funding татах + Paper үнэлгээ -> `data/reports/` commit -> Telegram |
