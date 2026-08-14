@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUNBUFFERED=1
cd /d "C:\Users\Mert Can\Desktop\Bitirme2"
echo Egitim basliyor...
python -u main.py --mode train
echo.
echo Egitim tamamlandi!
pause
