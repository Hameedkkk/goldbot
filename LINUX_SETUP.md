# XAUUSD ML Bot - Linux Setup Guide

## Important: Linux vs Windows

**On Linux:** You can develop, test, and train models locally.
**For Live Trading:** You need Windows + MetaTrader5. Run the bot on a Windows machine/VPS, not Linux.

---

## Step 1: Clone/Navigate to Project Directory

```bash
cd ~/Desktop/kd
pwd  # Verify you're in the right folder
```

---

## Step 2: Create Python Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Verify activation (you should see (venv) prefix in terminal)
which python
```

---

## Step 3: Upgrade pip and Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install all required packages
pip install -r requirements.txt
```

**Expected packages:**
- MetaTrader5 (will skip on Linux but needed for Windows execution)
- numpy, pandas, scikit-learn
- xgboost, tensorflow
- feedparser, vaderSentiment (for sentiment)

If you get an error about MetaTrader5 on Linux, **ignore it** — it's expected. The bot will work fine when run on Windows.

```bash
# Verify key packages installed
python -c "import numpy, pandas, sklearn, xgboost, tensorflow; print('✓ All ML packages OK')"
```

---

## Step 4: Prepare Configuration File

```bash
# Copy example config to active config
cp config.example.yaml config.yaml

# Edit config with your MT5 credentials
nano config.yaml
```

**Required edits in config.yaml:**
```yaml
mt5:
  login: YOUR_ACCOUNT_NUMBER      # e.g., 12345678
  password: "YOUR_PASSWORD"        # Your MT5 password
  server: "YourBroker-Server"     # e.g., "ICMarkets-Demo"
  terminal_path: null              # Leave null on Windows (auto-detect)
```

Save: `Ctrl+X → Y → Enter`

---

## Step 5: Test Import and Syntax (Linux Only)

Before moving to Windows, verify the bot code is valid:

```bash
# Check for syntax errors
python -m py_compile src/*.py

# Try importing main module
python -c "from src import main; print('✓ Bot code OK')"
```

---

## Step 6: Run on Windows Machine (REQUIRED FOR TRADING)

### Option A: Windows PC

1. **Install MetaTrader5** from your broker (e.g., ICMarkets, XM, etc.)
2. **Copy entire `/home/hameed/Desktop/kd` folder to Windows** (USB drive, cloud sync, etc.)
3. **On Windows, open PowerShell or CMD** in the project folder and run:

```bash
# Create virtual environment on Windows
python -m venv venv

# Activate it
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy your filled config.yaml (should already be in folder)

# Train and run live (train-live = train models + start trading)
python -m src.main --config config.yaml --mode train-live --epochs 8
```

### Option B: Windows VPS/Cloud (More Common)

1. **Rent a Windows VPS** (e.g., AWS EC2 Windows, DigitalOcean, Linode, Hetzner)
2. **SSH/RDP into Windows VPS**
3. **Install MetaTrader5** on the VPS
4. **Copy project and follow same steps as Option A**

---

## Step 7: Understanding Run Modes

Once on Windows with MT5 installed, choose your mode:

### Mode 1: Train + Live (Full Pipeline)
```bash
python -m src.main --config config.yaml --mode train-live --epochs 8
```
- Trains XGBoost and LSTM from last 4000 M5 bars
- Saves models to `models/` folder
- Starts live trading immediately after training
- **Best for:** First time setup, periodic model retraining

### Mode 2: Live Only (Use Saved Models)
```bash
python -m src.main --config config.yaml --mode live
```
- Loads pre-trained models from `models/` folder
- Starts trading immediately
- **Best for:** Daily restarts after model is trained
- **Requires:** Models already exist in `models/` folder

### Mode 3: Train Only (No Trading)
```bash
python -m src.main --config config.yaml --mode train --epochs 8
```
- Trains and saves models only
- Does not start trading
- **Best for:** Testing/optimizing models before live

---

## Step 8: Monitor the Bot

### Check log file in real-time:
```bash
tail -f logs/bot.log
```

### Stop the bot:
```bash
Ctrl+C
```

### Clear logs (after stopping):
```bash
rm logs/bot.log
```

---

## Troubleshooting

### Error: "MetaTrader5 initialize failed"
- You are on Linux or MT5 is not installed on Windows
- **Fix:** Run on Windows with MT5 installed

### Error: "MT5 login failed"
- Wrong credentials in config.yaml
- **Fix:** Verify login, password, server name from your MT5 terminal

### Error: "No rates returned from MT5"
- Symbol XAUUSD not available on your broker
- **Fix:** Replace with available symbol (GOLD, XAUUSD.xxx, etc.) in config.yaml

### Error: "Import 'MetaTrader5' could not be resolved"
- This is normal on Linux
- **Fix:** Code runs fine on Windows; this warning doesn't affect Linux local testing

### TensorFlow/LSTM training slow
- Normal on CPU; takes 1-2 minutes on M5 bars
- GPU recommended: install `tensorflow[and-cuda]` on Windows
- **For now:** Just wait, it's still training

---

## Quick Checklist

- [ ] Navigate to project folder: `cd ~/Desktop/kd`
- [ ] Create venv: `python3 -m venv venv`
- [ ] Activate venv: `source venv/bin/activate`
- [ ] Install deps: `pip install -r requirements.txt`
- [ ] Copy config: `cp config.example.yaml config.yaml`
- [ ] Edit config: `nano config.yaml` (add MT5 credentials)
- [ ] **Move to Windows machine with MT5**
- [ ] Activate venv on Windows: `.\venv\Scripts\activate`
- [ ] Install deps on Windows: `pip install -r requirements.txt`
- [ ] Run: `python -m src.main --config config.yaml --mode train-live --epochs 8`
- [ ] Monitor: `tail -f logs/bot.log`

---

## Next Steps

1. **Get MT5 credentials** from your broker
2. **Set up Windows machine** (laptop, VPS, or cloud)
3. **Copy project to Windows**
4. **Run the bot** using the commands above
5. **Monitor logs** and verify trades appear in MT5

For questions on any step, check the log file — it will tell you exactly what's happening.
