@echo off
chcp 65001 >nul
title Turkce Duygu Analizi
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Sanal ortam bulunamadi, kuruluyor. Bu islem birkac dakika surebilir...
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
echo.
echo  Turkce Duygu Analizi baslatiliyor...
echo  Tarayici birazdan acilacak: http://localhost:8501
echo  Kapatmak icin bu pencereyi kapatin.
echo.
.venv\Scripts\python -m streamlit run app\app.py --browser.gatherUsageStats false
pause
