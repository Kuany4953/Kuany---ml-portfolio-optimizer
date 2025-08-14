# ML-Enhanced Portfolio Construction Tool (with HRP & Black–Litterman)

Modern Streamlit dashboard for flexible ticker input, ML-aided expected returns, and multiple portfolio optimizers:
- MPT (Max Sharpe / Min Vol / Target Return)
- HRP (Hierarchical Risk Parity)
- Black–Litterman (market-implied prior + simple user tilts)

## Local Setup (VS Code)
```bash
cd ml_portfolio_tool
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## GitHub
```bash
git init
git add .
git commit -m "Initial commit: ML portfolio tool (MPT + HRP + BL)"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/ml_portfolio_tool.git
git push -u origin main
```

If GitHub rejects push with "fetch first", do:
```bash
git fetch origin
git pull --rebase origin main || true
git push -u origin main
```

## Streamlit Cloud
- New app → point to your repo, branch `main`
- Main file path: `streamlit_app.py`
- No secrets needed for Yahoo Finance.
