# Deploying to MilesWeb Server & Domain

> **Note:** Streamlit requires a **MilesWeb VPS / Cloud Server** (with SSH access) because it runs a persistent WebSocket server. Standard PHP/cPanel Shared Hosting does not support Streamlit WebSockets.

---

## 1. Prepare Files to Upload
Upload the project folder to `/var/www/share-analyzer` on your MilesWeb server (using **SFTP / FileZilla** or `git clone`).

**Do NOT upload** these local-only folders/files:
- `.venv/` *(you will create a fresh Linux `.venv` on the server)*
- `data/` *(local cache & logs)*
- `.env`, `.kite_session.json`, `.angel_session.json` *(create `.env` directly on the server)*

---

## 2. Install Python & Dependencies on MilesWeb Server (SSH)
Connect via SSH (`ssh root@YOUR_SERVER_IP`) and run:
```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip nginx certbot python3-certbot-nginx
cd /var/www/share-analyzer
chmod +x deploy/setup_milesweb.sh
./deploy/setup_milesweb.sh
```

Edit `.env` with your API keys:
```bash
nano /var/www/share-analyzer/.env
```

---

## 3. Start App 24/7 with `systemd`
```bash
sudo cp /var/www/share-analyzer/deploy/share-analyzer.service /etc/systemd/system/share-analyzer.service
sudo systemctl daemon-reload
sudo systemctl enable --now share-analyzer
sudo systemctl status share-analyzer
```

---

## 4. Connect Your Domain & HTTPS (Nginx + SSL)
1. Point your domain's **A Record** (`@` and `www`) in DNS to your **MilesWeb Server IP**.
2. Edit `deploy/nginx.conf` and replace `yourdomain.com www.yourdomain.com` with your actual domain:
   ```bash
   sudo cp /var/www/share-analyzer/deploy/nginx.conf /etc/nginx/sites-available/share-analyzer
   sudo ln -s /etc/nginx/sites-available/share-analyzer /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   ```
3. Enable free **HTTPS SSL**:
   ```bash
   sudo certbot --nginx -d yourdomain.com -d www.yourdomain.com
   ```

---

## 5. Update Zerodha & Angel One Settings
- **Zerodha (`https://developers.kite.trade/`):** Set your app's **Redirect URL** to `https://yourdomain.com`.
- **Angel One (`https://smartapi.angelbroking.com/`):** Set **Primary Static IP** to your **MilesWeb Server IP** and **Redirect URL** to `https://yourdomain.com`.
